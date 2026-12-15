# 02 DMA-BUF 后端与 CUDA 驱动接口

[返回目录](README.md) · [上一章：内核驱动](01-gdrdrv.md) · [下一章：使用与测试](03-usage.md)

- [如何选中 DMA-BUF](#如何选中-dma-buf)
- [显存怎样变成文件描述符](#显存怎样变成文件描述符)
- [文件描述符怎样变成 CPU 指针](#文件描述符怎样变成-cpu-指针)
- [逐个查看 CUDA 驱动接口](#逐个查看-cuda-驱动接口)

## 如何选中 DMA-BUF

DMA-BUF 是 Linux 的缓冲区共享机制。CUDA 驱动将显存地址范围导出成文件描述符。GDRCopy 用户库再把该描述符交给 Linux `mmap()`，取得可由 CPU 访问的虚拟地址。这条调用链由 NVIDIA 驱动承担导出和映射，应用可以只安装 GDRCopy 用户库。 [GDRCopy 后端说明][upstream-dmabuf] · [NVIDIA CUDA 导出接口][cuda-export]

```mermaid
flowchart TD
    A["gdr_open"]
    B{"环境变量值等于 1？"}
    C["打开 /dev/gdrdrv 并检查接口版本"]
    D{"初始化 gdrdrv 成功？"}
    E["选中 GDR_USE_GDRDRV"]
    F["动态加载 libcuda.so 并检查 CUDA 驱动版本"]
    G{"至少一张可见 GPU 支持 DMA-BUF mmap？"}
    H["选中 GDR_USE_DMABUF"]
    I["返回 NULL"]
    A --> B
    B -->|"否"| C --> D
    D -->|"是"| E
    D -->|"否"| F
    B -->|"是，跳过 gdrdrv"| F
    F -->|"初始化成功"| G
    F -->|"失败，包括版本低于 13.3"| I
    G -->|"是"| H
    G -->|"否或探测失败"| I
```

**图 5　`gdr_open()` 的选择树。** 环境变量是 `GDRCOPY_USE_DMABUF_MMAP`。检查发生在每次 `gdr_open()` 时，结果保存在 `g->cache_backend`。后续 pin 和 map 沿同一后端执行。默认情况下，设备节点不可访问、版本查询失败或库与模块版本不兼容，都可能让这次打开落到 DMA-BUF。固定具体缓冲区失败时没有逐缓冲区回退。 [优先顺序和版本检查][open] · [固定分流][pin-dispatch] · [映射分流][map-dispatch]

`gdr_cuda_ftable_init()` 使用 `dlopen("libcuda.so", RTLD_LAZY)` 加载用户态 CUDA 驱动，用 `dlsym()` 找到 `cuDriverGetVersion` 与 `cuGetProcAddress`。最低版本值是 `13030`，也就是 CUDA 驱动接口 13.3。函数表按这个版本请求其余 12 个操作函数，因此实际使用的 CUDA 版本以驱动报告为准。成功后 `gdr_cuda_init()` 调 `cuInit(0)`，维护函数表引用计数。 `gdr_open()` 枚举的是进程可见 GPU，遇到第一个报告支持 `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED` 的设备即通过该检查。固定时仍需验证缓冲区归属的 GPU。 [动态加载与版本门槛][cuda-loader] · [设备枚举与属性][cuda-device]

## 显存怎样变成文件描述符

```mermaid
sequenceDiagram
    participant A as 应用
    participant U as libgdrapi.so
    participant C as libcuda.so
    participant L as Linux 内核
    A->>U: gdr_pin_buffer_v2()
    Note over U: 按主机页对齐范围
    U->>C: cuPointerGetAttribute()
    U->>C: cuDeviceGet()
    U->>C: cuDeviceGetAttribute()
    U->>C: cuCtxGetCurrent()
    opt 当前线程没有 CUDA 上下文
        U->>C: cuDevicePrimaryCtxRetain()
        U->>C: cuCtxSetCurrent()
    end
    U->>C: cuMemGetHandleForAddressRange()
    C-->>U: 返回 DMA-BUF 文件描述符
    U-->>A: 保存描述符并返回 gdr_mh_t
    A->>U: gdr_map_v2()
    U->>L: mmap(dma_buf_fd, page_offset)
    L-->>U: CPU 虚拟地址
    U-->>A: 返回 cpu_ptr
```

**图 6　从 CUDA 设备地址到 CPU 指针。** CUDA 导出步骤在 `gdr_pin_buffer_dmabuf()`，Linux 映射步骤在 `gdr_map_dmabuf()`。导出结果先保存到用户库的内存句柄里。应用拿到的公共句柄与底层 DMA-BUF 文件描述符是两种对象。 [导出实现][pin-dmabuf] · [映射实现][map-dmabuf]

1. **对齐导出范围。** 使用 `g->page_size` 与 `g->page_mask`。计算 `aligned_ptr = align_down(addr, host_page_size)`、`offset = addr - aligned_ptr`、`aligned_size = align_up(size + offset, host_page_size)`。CUDA 要求导出地址与长度按主机页对齐，并覆盖一段实际存在且满足导出条件的分配。这里的页大小取自 Linux `sysconf(_SC_PAGESIZE)`。 [主机页初始化][open] · [对齐计算][pin-dmabuf] · [CUDA 参数约束][cuda-export]
2. **定位目标 GPU。** `cuPointerGetAttribute(..., CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, aligned_ptr)` 得到设备序号。通过 `cuDeviceGet()` 转为 `CUdevice`，再检查该 GPU 的 `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED`。如果目标设备的属性没打开，固定返回 `ENOTSUP`，即使另一张 GPU 曾使 `gdr_open()` 成功。 [设备识别及失败路径][pin-dmabuf] · [设备属性检查][cuda-device]
3. **确定预期缓存属性。** GDRCopy 用 `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES` 判断是否按一致性平台处理。查询失败时按非一致性处理。默认情况下一致性平台记为 `GDR_MAPPING_TYPE_CACHING`，其他平台记为 `GDR_MAPPING_TYPE_WC`。若传 `GDR_PIN_FLAG_FORCE_PCIE`，向 CUDA 传 `CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE`，并记为 `WC`。CUDA 在支持条件满足时提供 PCI Express BAR1 路径。 [属性与导出标志][pin-dmabuf] · [一致性查询][cuda-device] · [CUDA 标志语义][cuda-export]
4. **准备当前线程的 CUDA 上下文。** `cuCtxGetCurrent()` 返回空时，才临时保留目标 GPU 的主上下文并将其设置为当前上下文。导出或错误退出后，临时上下文会被清除并释放引用。当前线程已有上下文时沿用原上下文，因此调用方应为所操作的分配建立正确的 CUDA 上下文。 [上下文使用与清理][pin-dmabuf]
5. **导出并保存。** `cuMemGetHandleForAddressRange()` 的句柄类型为 `CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD`，通过 `&dma_buf_fd` 写回 Linux 文件描述符。库保存到 `mh->backend.dmabuf_memh`，同时记录 `va`、`page_offset`、`mapped_size`、`page_size` 和预期映射类型。此时外层 `mh->mapping_type` 仍为 `GDR_MAPPING_TYPE_NONE`。 [导出与结构赋值][pin-dmabuf]

## 文件描述符怎样变成 CPU 指针

`gdr_map_dmabuf()` 使用 `mmap(NULL, rounded_size, PROT_READ | PROT_WRITE, MAP_SHARED, dma_buf_fd, page_offset)`。映射到 CPU 地址空间的权限由调用参数和底层映射共同决定，缓存属性由 CUDA 驱动导出的映射决定。成功后 GDRCopy 将本次 CPU 地址和长度保存在 `cpu_mapped_va`、`cpu_mapped_len`，更新 `mh->mapping_type` 和计数。 `gdr_get_info_v2()` 从用户态记录读出信息。 [map 和状态更新][map-dmabuf] · [查询信息][dmabuf-info]

| 情况 | 本提交的实际行为 |
| --- | --- |
| `GDR_MAP_FLAG_DEFAULT` | 接受导出时确定的映射类型 |
| 显式请求等于导出类型 | 接受。例如已导出写合并映射时，请求 `GDR_MAP_FLAG_REQ_WC_MAPPING` 可以通过 |
| 显式请求与导出类型不同 | 若 `mmap()` 已成功，先撤销本次映射，然后返回 `EINVAL`。由于此路径会先写输出地址，应仅在函数返回成功后使用该指针 |
| 设备内存类型请求 | 当前导出逻辑只记录 `WC` 或 `CACHING`，显式 `DEVICE` 请求无法匹配 |
| 非主机页对齐的起始地址 | 导出阶段会把范围扩到页边界，但此版本 map 将 `page_offset` 直接用作文件字节偏移。非零的小页内偏移无法满足 Linux `mmap()` 的偏移对齐约束。使用对齐的起始地址，映射后再加子区间偏移 |

README 对显式请求的措辞容易被理解为只能使用默认标志。源码第 658 行的判断允许与当前导出类型一致的显式请求。Linux 要求 `mmap()` 的文件偏移是主机页大小的整数倍，因此也不能把 pin 阶段的范围扩展理解为支持任意非对齐地址直接 map。 [显式请求说明][upstream-dmabuf] · [实际判断与偏移][map-dmabuf] · [Linux mmap 参数][linux-mmap]

**释放顺序。** `gdr_unmap()` 用返回的 CPU 基址、原映射长度调用 `munmap()`，清空映射状态。`gdr_unpin_buffer()` 关闭该范围的文件描述符并释放句柄，源码也会尝试清理该句柄仍保留的 CPU 映射。`gdr_close()` 解除剩余固定并减少 CUDA 函数表的引用计数，最后一个引用关闭时才卸载动态库。对每个固定范围都会持有一个描述符，批量长期固定时受进程文件描述符额度约束。该后端报告持久映射模式，回调标志固定为 `0`，计时字段为 `0`。 `gdr_driver_get_version()` 直接查询 `gdrdrv` 文件描述符，调用前应先确认本句柄使用字符设备后端。 [unmap][u-unmap] · [unpin 和回调标志][u-unpin] · [关闭顺序][u-close] · [版本和属性读取][u-attrs]

## 逐个查看 CUDA 驱动接口

| CUDA 驱动接口 | 调用时机 | 参数与返回值怎么用 |
| --- | --- | --- |
| `cuDriverGetVersion` | 加载驱动库后 | 输出版本整数，`driver_version >= 13030` 才继续 |
| `cuGetProcAddress` | 填充函数表 | 以函数名称和版本取得函数指针，查不到需要的符号则初始化失败 |
| `cuInit` | 填表成功后 | 传 `0` 初始化 CUDA 驱动接口 |
| `cuDeviceGetCount` | 打开 DMA-BUF 后端 | 返回可见设备数量，供能力枚举 |
| `cuDeviceGet` | 枚举设备和固定缓冲区 | 将设备序号转换为 `CUdevice` |
| `cuDeviceGetAttribute` | 后端探测及固定 | 查 `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED` 与 `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES` |
| `cuPointerGetAttribute` | 固定具体缓冲区 | 用 `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL` 从显存地址得到设备序号 |
| `cuCtxGetCurrent` | 导出前 | 查询调用线程当前上下文，决定是否执行临时上下文分支 |
| `cuDevicePrimaryCtxRetain` | 当前上下文为空时 | 保留目标设备主上下文，获得 `CUcontext` |
| `cuCtxSetCurrent` | 临时设置与清理 | 设定当前线程的 CUDA 上下文，退出时用 `NULL` 清除 |
| `cuMemGetHandleForAddressRange` | 固定显存范围的核心步骤 | 将设备地址范围导出为 DMA-BUF 文件描述符 |
| `cuDevicePrimaryCtxRelease` | 临时上下文清理 | 归还本次固定所取得的主上下文引用 |
| `cuGetErrorName` | CUDA 调用失败 | 把 `CUresult` 转成错误符号名，供日志定位 |
| `cuGetErrorString` | CUDA 调用失败 | 把 `CUresult` 转成错误描述，供日志定位 |

[动态符号和初始化][cuda-loader] · [设备查询实现][cuda-device] · [导出的完整调用点][pin-dmabuf] · [错误日志宏][cuda-errors]

应用侧还会用 `cuMemAlloc()`、`cuMemCreate()` 等接口准备显存。CUDA 的 `cuMemMap()` 负责给 CUDA 虚拟地址绑定底层分配，GDRCopy 的 `gdr_map_v2()` 负责建立 CPU 地址空间中的映射。源码中的两类地址空间及其释放接口可对照 [第 03 章的分配方式与示例](03-usage.md#如何准备显存)。

[upstream-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L90-L140
[open]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L112-L248
[u-close]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L250-L282
[pin-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L284-L355
[pin-dispatch]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L400-L441
[u-unpin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L443-L490
[dmabuf-info]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L493-L506
[map-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L637-L680
[map-dispatch]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L682-L722
[u-unmap]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L724-L764
[u-attrs]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1483-L1564
[cuda-loader]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.c#L32-L222
[cuda-device]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.c#L224-L307
[cuda-errors]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.h#L82-L97
[cuda-export]: https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html
[linux-mmap]: https://man7.org/linux/man-pages/man2/mmap.2.html

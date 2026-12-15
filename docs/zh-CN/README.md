# GDRCopy 驱动与源码导读

> 分析基线为 `maxiaoxuxu/gdrcopy` 的 [`0d85ee38d696495592c1d589ab42e021d35cda61`](https://github.com/maxiaoxuxu/gdrcopy/commit/0d85ee38d696495592c1d589ab42e021d35cda61)。用户态库接口与 `gdrdrv` 模块的版本宏均为 **2.7**。文中的源码链接固定到该提交，便于对照行号。

上游变更日志将 DMA-BUF `mmap()` 后端列为 **2.6** 引入的功能。若对照 2.5.x 或更早的源码，先从 `gdrdrv` 路径读起。 [版本变更记录][release-history]

## 阅读目录

| 章节 | 从哪里看 | 能回答什么 |
| --- | --- | --- |
| [01 内核驱动与 NVIDIA 接口](01-gdrdrv.md) | `gdrdrv_init()` → `__gdrdrv_pin_buffer()` → `gdrdrv_mmap()` | 模块怎么加载，向 NVIDIA 驱动传什么，页表如何变成 CPU 指针，何时取消映射 |
| [02 DMA-BUF 后端与 CUDA 驱动接口](02-dmabuf.md) | `gdr_open()` → `gdr_cuda_init()` → `gdr_pin_buffer_dmabuf()` | 如何选择后端，`cu*` 函数如何加载和调用，导出的文件描述符交给谁 |
| [03 使用、数据复制与验证](03-usage.md) | `tests/copylat.cpp`、`tests/common.cpp`、`gdr_copy_*_mapping()` | 如何按平台运行两种后端，怎样选择映射类型，怎样观察同步、延迟和带宽 |

## 先理解一块显存如何有两个地址

假设应用用 `cuMemAlloc()` 申请一块显存，得到 GPU 虚拟地址 `device_ptr`。GPU 内核通过这个地址访问数据。应用再用 GDRCopy 为这块显存建立用户态映射，得到 CPU 虚拟地址 `cpu_ptr`。两个指针的数值属于各自的地址空间，成功映射后可以指向同一块底层显存。CPU 向 `cpu_ptr` 写入，数据就进入 GPU 可访问的显存。

- **固定显存范围（pin）**取得建立 CPU 映射所需的资源。内核路径得到 NVIDIA 页表，另一条路径得到 DMA-BUF 文件描述符。
- **建立映射（map）**让 Linux 把显存范围映射到当前进程的 CPU 虚拟地址空间，返回 CPU 指针。对同一块缓冲区，通常一次固定、一次映射，随后多次复制。
- **复制（copy）**由应用线程在用户态执行 CPU 读写。写入时 CPU 从主机缓冲区读取、向显存映射写入。读回时方向相反。

```mermaid
flowchart TB
    A["应用通过 CUDA 申请显存"]
    P["device_ptr · GPU 虚拟地址"]
    B{"gdr_open 选择后端"}
    C["gdrdrv · 向 NVIDIA 内核驱动获取页表"]
    D["DMA-BUF · 向 CUDA 驱动导出描述符"]
    M["mmap 建立 CPU 映射并返回 cpu_ptr"]
    H["应用线程读取或写入 cpu_ptr"]
    G["同一块底层显存"]
    A --> P --> B
    B --> C --> M
    B --> D --> M
    M --> H
    P -->|"GPU 侧访问"| G
    H -->|"CPU 侧访问"| G
```

**图 1　从显存分配到两侧访问。** `device_ptr` 是应用交给 `gdr_pin_buffer_v2()` 的地址，`cpu_ptr` 是 `gdr_map_v2()` 的输出。标准复制函数的入参是 `cpu_ptr` 和普通主机缓冲区地址。PCI Express 平台常通过 GPU 基址寄存器窗口 BAR1 暴露显存。具备 CPU 与 GPU 内存一致性的某些平台也可以建立可缓存映射。 [公共接口与参数][public] · [复制入口][copy] · [NVIDIA 显存访问机制][nvidia-rdma]

## 两种后端与各自的映射选项

| 比较项 | `gdrdrv` 字符设备 | DMA-BUF `mmap()` |
| --- | --- | --- |
| 启用方法 | `gdr_open()` 默认优先尝试，需能打开 `/dev/gdrdrv` 并通过版本检查 | 前者初始化失败时尝试，或者预先设置 `GDRCOPY_USE_DMABUF_MMAP=1` 直接选用 |
| 谁给出映射资源 | NVIDIA 内核模块 `nvidia.ko` 返回 `nvidia_p2p_page_table_t` | 用户态 CUDA 驱动导出一个 Linux DMA-BUF 文件描述符 |
| `mmap()` 的对象 | `g->fd` 对应的字符设备，offset 编码内核 `handle` | `dma_buf_fd`，offset 取 `page_offset`，建议使用页对齐的显存起始地址 |
| 后端依赖 | NVIDIA GPU 驱动、匹配的 `gdrdrv.ko`、设备节点访问权限 | CUDA 驱动接口版本至少 13.3，且目标 GPU 支持 DMA-BUF CPU 映射 |
| 固定资源的生命周期 | 持久模式与非持久模式，可由模块参数和 NVIDIA 驱动能力决定 | 持久模式，按固定范围保存文件描述符，直到 `gdr_unpin_buffer()` |
| CPU 映射属性 | 默认按显存页和平台选择，可请求写合并、可缓存或设备内存属性，驱动判断能否满足 | CUDA 驱动在导出时确定属性，显式请求只有与导出类型吻合才通过 |
| 复制由谁执行 | CPU 应用线程 | CPU 应用线程 |

[后端初始化与选择][open] · [固定分派][pin] · [映射分派][map] · [持久模式判定][persistent]

这里有三组独立的参数。**后端**决定调用 `gdrdrv` 还是 DMA-BUF。**持久性**决定固定的资源如何撤销，主要由驱动模式决定。**映射属性**决定 CPU 访问行为，包括写合并（`WC`）、可缓存（`CACHING`）和设备内存（`DEVICE`）。`GDR_PIN_FLAG_FORCE_PCIE` 是固定阶段的底层路径选择，`GDR_MAP_FLAG_REQ_WC_MAPPING` 是映射阶段的 CPU 属性请求，两者作用在不同阶段。

## GDRCopy 与 GPUDirect RDMA 的关系

| 路径 | 谁执行每次数据传输 | 显存映射或注册交给谁 |
| --- | --- | --- |
| GDRCopy 的 `gdrdrv` 后端 | CPU 应用线程 | `gdrdrv` 使用 NVIDIA 给出的物理页信息，建立 CPU 页表映射 |
| GDRCopy 的 DMA-BUF 后端 | CPU 应用线程 | Linux `mmap(dma_buf_fd, …)` 建立用户态 CPU 映射 |
| 网卡访问 GPU 显存的 GPUDirect RDMA | 支持远程直接内存访问的网卡 | 网卡驱动或通信库完成设备侧内存注册，支持 DMA-BUF 的路径可将文件描述符交给 `ibv_reg_dmabuf_mr()` |

GDRCopy 借用了 GPUDirect RDMA 的显存访问能力。区分实际用途时，沿着 NVIDIA 交出的资源继续看即可。**页信息或 DMA-BUF 用于构建 CPU 虚拟地址映射时，执行读写的是 CPU。显存注册给网卡后，执行远程数据传输的是网卡。** [NVIDIA GPUDirect RDMA 说明][nvidia-rdma] · [网卡内存注册][rdma-verbs]

[public]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L69-L195
[copy]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1411-L1457
[open]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L112-L248
[pin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L284-L441
[map]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L570-L722
[persistent]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L481-L505
[nvidia-rdma]: https://docs.nvidia.com/cuda/gpudirect-rdma/index.html
[rdma-verbs]: https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html
[release-history]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/CHANGELOG.md#L7-L24

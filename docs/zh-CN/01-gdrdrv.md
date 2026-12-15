# 01 内核驱动与 NVIDIA GPU 接口

[返回目录](README.md) · [下一章：DMA-BUF 后端](02-dmabuf.md)

- [驱动从哪里开始](#驱动从哪里开始)
- [地址和句柄如何传递](#地址和句柄如何传递)
- [固定显存并拿到 NVIDIA 页表](#固定显存并拿到-nvidia-页表)
- [把显存页映射到 CPU 虚拟地址](#把显存页映射到-cpu-虚拟地址)
- [释放与失效回调](#释放与失效回调)
- [驱动调用的 GPU 接口清单](#驱动调用的-gpu-接口清单)

## 驱动从哪里开始

`src/gdrdrv/gdrdrv.c` 实现 Linux 字符设备驱动 `gdrdrv.ko`。构建时引入 NVIDIA 驱动源目录中的 `nv-p2p.h`，运行时调用 `nvidia.ko` 导出的内核符号。仓库里的 `nv-p2p-dummy.c` 提供编译期的同签名符号，用于生成对应的内核模块符号版本。实际 `nvidia_p2p_*()` 的实现位于 NVIDIA 驱动，源代码安装目标只安装 `gdrdrv.ko`。 [驱动头文件][k-header] · [构建与安装][k-build] · [编译期占位模块][k-dummy]

模块加载时，`gdrdrv_init()` 用 `register_chrdev()` 注册 `gdrdrv_fops`。按开源 NVIDIA 模块构建时，`class_create()` 与 `device_create()` 可走内核设备节点创建流程。按专有 NVIDIA 模块构建时，由用户态安装脚本或包钩子创建节点。随后初始化平台能力，建立 `/proc/driver/gdrdrv/params`。 [设备注册与平台探测][k-init] · [节点创建脚本][devnode] · [运行参数][k-proc]

| Linux 入口 | 驱动函数 | 做什么 |
| --- | --- | --- |
| `open("/dev/gdrdrv", …)` | `gdrdrv_open()` | 创建一次打开记录，初始化内存区域链表、进程身份和文件映射空间 |
| `ioctl(fd, cmd, …)` | `gdrdrv_unlocked_ioctl()` → `gdrdrv_ioctl()` | 检查命令类型和调用进程，分派固定、解除固定、信息查询等操作 |
| `mmap(…, fd, offset)` | `gdrdrv_mmap()` | 用文件偏移找到对应显存区域，把 NVIDIA 返回的页映射进 CPU 页表 |
| `munmap(cpu_ptr, size)` | Linux 虚拟内存管理 → `gdrdrv_vma_close()` | 解除用户态映射，关联的区域回到未映射状态，固定资源由 unpin 路径释放 |
| 最后一个文件引用释放 | `gdrdrv_release()` | 清理剩余区域、页引用和 `gdr_info_t` |

[文件操作表][k-init] · [打开与关闭][k-open] · [控制命令分派][k-ioctl] · [映射关闭回调][k-vmaclose]

## 地址和句柄如何传递

| 对象或字段 | 谁创建或赋值 | 下一步交给谁 |
| --- | --- | --- |
| CUDA 设备地址 `addr` | 应用的 CUDA 分配函数返回 | 应用把它传给 `gdr_pin_buffer_v2()`，用户库填入 `params.addr` |
| 用户态 `gdr_t` 和 `g->fd` | `gdr_open()` 分配 `struct gdr`，打开 `/dev/gdrdrv` | 后续 `ioctl()`、`mmap()` 均使用此文件描述符。固定记录在 `g->memhs` 中 |
| `filp->private_data` | `gdrdrv_open()` 填入每次打开独有的 `gdr_info_t` | `ioctl()` 和 `mmap()` 的驱动入口取回它，使用 `tgid`、`mr_list` 和 `lock` |
| `gdr_mr_t` | `__gdrdrv_pin_buffer()` 创建一条显存区域记录 | 插入 `info->mr_list`，供映射、查询和解除固定使用 |
| `mr->va`、`mr->offset`、`mr->mapped_size` | `__gdrdrv_pin_buffer()` 根据请求地址和大小计算 | `mr->va` 与 `mr->mapped_size` 传给 NVIDIA 取页，`mr->offset` 供 `gdrdrv_mmap()` 校验 |
| `mr->page_table` | NVIDIA 函数通过 `&page_table` 输出，`__gdrdrv_pin_buffer()` 将其保存 | `gdrdrv_mmap()` 读取其中的 `entries` 和 `pages[p]->physical_address` |
| 内核 `handle` | `gdr_generate_mr_handle()` 基于 `info->next_handle` 生成，`copy_to_user()` 返回 | 用户库存入 `mh->backend.gdrdrv_memh.handle`，`mmap()` 时将它编码成文件偏移 |
| 公共句柄 `gdr_mh_t` | 用户库把自己的 `gdr_memh_t *` 编码进 `gdr_mh_t.h` | 应用把公共句柄传给 map、copy、unmap 和 unpin。用户库从中取回相应内部状态 |
| `mr->vma` 和 `mr->mapping` | `gdrdrv_mmap()` 在全部页映射成功后保存 | 后续撤销用它们定位映射。CPU 侧虚拟地址由 Linux 作为 `mmap()` 的返回值交给应用 |

[用户态结构与句柄转换][u-struct] · [内核结构][k-struct] · [固定命令及输出][k-pin-v2] · [页表赋值和句柄发布][k-pin] · [映射提交][k-mmap]

`info->lock` 保护文件下的区域链表和 handle 查找。单个区域用 `mr->sem` 保护页表、映射和回调状态。常规查找先持有 `info->lock`，再取得目标 `mr->sem`，随后释放文件级锁。NVIDIA 失效回调直接拿 `mr->sem`，因为调用来自 NVIDIA 驱动内部，继续拿 `info->lock` 可能形成锁反序。 [按 handle 查找][k-lookup] · [NVIDIA 回调][k-callback]

## 固定显存并拿到 NVIDIA 页表

```mermaid
sequenceDiagram
    participant A as 应用
    participant U as libgdrapi.so
    participant K as gdrdrv
    participant N as nvidia.ko
    A->>U: gdr_open()
    U->>K: open 和 GET_VERSION
    K-->>U: fd 和驱动版本
    U-->>A: gdr_t
    A->>U: gdr_pin_buffer_v2()
    U->>K: ioctl PIN_BUFFER_V2
    Note over K: __gdrdrv_pin_buffer()
    alt 持久模式且有独立 API
        K->>N: nvidia_p2p_get_pages_persistent()
    else 非持久模式或旧版接口
        K->>N: nvidia_p2p_get_pages()
    end
    N-->>K: page_table
    Note over K: 验证页表并登记 mr
    K-->>U: copy_to_user 返回内核 handle
    U-->>A: 不透明句柄 gdr_mh_t
```

**图 2　固定显存的跨层调用。** 驱动给 NVIDIA 传入对齐的地址和长度，旧接口还接收 `p2p_token`、`va_space`、回调及其参数。应用拿到的 `gdr_mh_t` 要继续交给 map 才能获得 CPU 地址。 [用户库固定路径][u-pin] · [取页与返回 handle][k-pin]

1. **用户层封装控制命令。** `gdr_pin_buffer_v2()` → `gdr_pin_buffer_internal()` → `gdr_pin_buffer_gdrdrv()`。驱动接口版本达到 2.5 时走 `GDRDRV_IOC_PIN_BUFFER_V2`。旧版驱动使用旧控制命令，只接受默认固定标志。本提交的用户库在新版驱动上也会将旧公开接口 `gdr_pin_buffer()` 转成 v2 控制命令，旧式 token 因而只在旧控制命令路径传递。 [用户库调用链][u-pin] · [版本常量][driver-abi]
2. **驱动按 GPU 页对齐范围。** `mr->va = align_down(addr, 64 KiB)`，`mr->mapped_size = align_up(addr + size, 64 KiB) - mr->va`，`mr->offset = addr - mr->va`。先初始化 `mr` 和读写信号量，再持写锁调用 NVIDIA 接口，以免取页刚完成时失效回调先改动区域。 [对齐、锁及调用][k-pin]
3. **选择持久或回调模式。** `gdr_use_persistent_mapping()` 同时检查模块参数 `use_persistent_mapping` 和 NVIDIA 驱动能力。模块参数默认是 `1`。实际调用取决于编译时 NVIDIA 头文件暴露的接口。 [模块参数][k-param] · [持久能力][k-persistent]
4. **验证和发布。** 取页成功后记录 `page_table` 并增加驱动取页计数。检查 NVIDIA 页表版本，虽然代码能识别 4、64、128 KiB 枚举，当前映射实现只接受 **64 KiB**。完成后分配 handle，插入链表，再把 handle 返回给用户库。控制命令的结果拷贝失败时，会撤销已创建的内核区域。 [页表校验和发布][k-pin] · [返回失败的回收][k-pin-v2]

| 实际路径 | 如何选中 | 给 NVIDIA 的回调与释放配对 |
| --- | --- | --- |
| 独立持久接口 | `NVIDIA_P2P_CAP_GET_PAGES_PERSISTENT_API` 可用，且持久模式开启 | `nvidia_p2p_get_pages_persistent()` 无回调参数，配对 `nvidia_p2p_put_pages_persistent()` |
| 旧式持久接口 | 缺少独立接口，但有 `NVIDIA_P2P_CAP_PERSISTENT_PAGES` 且 `nvidia_p2p_cap_persistent_pages` 为真，模块参数开启 | 旧接口 `nvidia_p2p_get_pages()` 传 `NULL` 回调，配对 `nvidia_p2p_put_pages()` |
| 非持久接口 | 模块参数关闭，或相关持久能力不可用 | `nvidia_p2p_get_pages()` 注册 `gdrdrv_get_pages_free_callback` 和 `mr`。正常解除固定用 `nvidia_p2p_put_pages()`，NVIDIA 发起失效时由回调释放页表 |

旧接口的空回调仅用于相应的旧驱动分支。独立持久接口存在时，代码把“持久”“带失效回调”分成两组调用。指定 `GDR_PIN_FLAG_FORCE_PCIE` 还要求模块支持持久模式、构建头文件存在 `NVIDIA_P2P_FLAGS_FORCE_BAR1_MAPPING`，并且实际设备能提供所请求的窗口。公开头文件列出的条件包括编译与运行时 NVIDIA 驱动 R570 或更新。 [取页分支与标志][k-pin] · [释放分支][k-free] · [公开标志说明][u-pin-flags] · [NVIDIA API 变更][nvidia-rdma]

## 把显存页映射到 CPU 虚拟地址

```mermaid
flowchart TB
    A["gdr_map_v2"]
    B["gdr_map_gdrdrv 请求 CPU 映射属性"]
    C["mmap 字符设备，offset = handle × 主机页大小"]
    D["gdrdrv_mmap 从 vm_pgoff 还原 handle"]
    E{"页表、范围、对齐和失效状态均通过？"}
    F["选择页属性并合并连续物理页"]
    G["gdrdrv_remap_gpu_mem 计算 PFN"]
    H["Linux remap 建立 CPU 页表项"]
    I["mmap 返回 CPU 地址，GET_INFO 返回实际属性"]
    J["返回映射错误"]
    A --> B --> C --> D --> E
    E -->|"是"| F --> G --> H --> I
    E -->|"否"| J
```

**图 3　固定之后，CPU 页表如何建立。** 映射属性请求是支持该命令的驱动上的步骤。页帧号 `PFN` 由 NVIDIA 返回的物理地址右移 Linux 主机页的位数得到。 [用户态 map][u-map] · [内核 map][k-mmap] · [Linux 重映射调用][k-remap]

1. **文件偏移用于传 handle。** 用户态把 `size` 按主机页向上取整，把 `handle << g->page_shift` 作为文件偏移。Linux 把字节偏移换算为主机页单位，存入 `vma->vm_pgoff`。驱动用它取回 `handle`。例如主机页是 4 KiB，handle 为 `0x20`，传入的字节偏移就是 `0x20000`，回到驱动时 `vm_pgoff` 是 `0x20`。这些 handle 对应的文件区间避免相互重叠，失效时可按文件区间定位。 [偏移编码][u-map] · [句柄分配][k-handle]
2. **检查显存和进程。** 驱动检查调用进程、是否已映射、是否收到回调、是否有有效页表、长度是否超出页表覆盖范围。特别注意，固定时允许把起始地址向下对齐以覆盖请求范围，但 `gdrdrv_mmap()` 会拒绝 `mr->offset != 0`。应用若要访问显存中的非对齐子区间，应从对齐地址固定和映射，再在 CPU 指针上加上子区间偏移。 [对齐和页表检查][k-mmap]
3. **选择 CPU 页属性。** 先采用通过审核的显式请求。默认优先选择可缓存映射，其次检查平台是否要求 Device 映射，末尾使用写合并映射。可缓存判断先看平台能力，再检查首个页帧是否是系统内存，或在兼容页表版本下检查 `NVIDIA_P2P_PAGE_TABLE_FLAGS_CPU_CACHEABLE`。Arm64 平台初始化时允许进一步检测缓存能力，并针对特定 BlueField-3 根设备设置 Device 映射要求。 [平台能力][k-init] · [页属性检查][k-struct] · [显式请求判断][k-req] · [默认顺序][k-mmap]
4. **把物理页落到 CPU 地址空间。** `gdrdrv_mmap()` 扫描 `pages[p]->physical_address`。每当相邻页刚好相差 64 KiB，就合并成同一段。驱动把每段接到相邻 CPU 虚拟地址，单段长度取剩余映射大小与连续段长度中的较小值。`gdrdrv_remap_gpu_mem()` 设定 `vm_page_prot`，将 `paddr >> PAGE_SHIFT` 传给 Linux 的 `io_remap_pfn_range()` 或兼容分支的 `remap_pfn_range()`。在特定 x86 页属性表（PAT）条件下，不覆盖整个虚拟区间的连续段还会按主机页拆开调用。 [扫描与映射循环][k-mmap] · [页保护与主机页分段][k-remap]

例如 NVIDIA 给出三个 64 KiB 页，物理首地址分别为 `0x100000`、`0x110000`、`0x300000`。要映射 192 KiB 时，前两页是一段 128 KiB，第三页单独 64 KiB。设 Linux 选择的 CPU 虚拟首地址为 `V`。

| remap 次序 | 物理地址范围，右端不含 | CPU 虚拟地址范围，右端不含 | 4 KiB 主机页下起始 PFN |
| --- | --- | --- | --- |
| 第一段 | `[0x100000, 0x120000)` | `[V, V + 128 KiB)` | `0x100` |
| 第二段 | `[0x300000, 0x310000)` | `[V + 128 KiB, V + 192 KiB)` | `0x300` |

这个地址例子解释了为什么应用可以顺着一个 CPU 指针访问连续的 192 KiB，即使 NVIDIA 返回的第三个物理页与前两页不连续。 [物理段合并与虚拟地址递增][k-mmap]

## 释放与失效回调

```mermaid
flowchart TB
    M["已固定并已映射的 mr"]
    A["应用正常结束访问"]
    B["gdr_unmap 调用 munmap"]
    C["gdr_unpin_buffer 解除固定"]
    D{"mr 还持有 page_table？"}
    E["调用对应的 NVIDIA put_pages"]
    F["移除并释放 mr"]
    N["NVIDIA 发起失效，仅带回调模式"]
    O["回调置 cb_flag，释放 NVIDIA 页表"]
    P["撤销 CPU 页表项并清空 mr 的页表"]
    M --> A --> B --> C --> D
    D -->|"有"| E --> F
    D -->|"回调已处理"| F
    M --> N --> O --> P
    P -->|"应用后续解除映射并 unpin"| C
```

**图 4　正常清理和 NVIDIA 主动失效。** CPU 映射撤销与 NVIDIA 页引用释放属于两个动作。带回调模式要处理二者的先后以及与主动释放的并发。 [回调与计数][k-callback] · [解除固定与释放][k-free]

- **正常清理。** 应用停止 CPU 与 GPU 对缓冲区的访问后，按 `gdr_unmap()` → `gdr_unpin_buffer()` 执行。虚拟内存区域（VMA）的关闭回调清空 `mr->vma` 和 `cpu_mapping_type`。解除固定先从 `mr_list` 移除区域，若尚有映射则撤销，再调用对应的 NVIDIA put 接口。随后可调用 `gdr_close()` 和 CUDA 分配器的释放接口。 [VMA 关闭][k-vmaclose] · [解除固定][k-unpin] · [释放配对][k-free]
- **NVIDIA 主动使映射失效。** 非持久映射期间，CUDA 分配释放等事件可能让 NVIDIA 驱动调用先前注册的回调。回调持有 `mr->sem` 写锁，设置 `cb_flag = 1`，调用 `nvidia_p2p_free_page_table()`，通过 `unmap_mapping_range()` 撤销现有 CPU 页表项，将 `mr->page_table` 清空。应用仍要清理自己的映射与句柄。`gdr_get_callback_flag()` 通过 `GET_CB_FLAG` 查询内核标志，检查和访问之间仍需由应用管理缓冲区生命周期。 [撤销映射][k-struct] · [回调实现][k-callback] · [用户查询][u-cb]
- **回调与主动 unpin 竞争。** 主动释放发现区域还有页表时，会先放开 `mr->sem` 再调用 NVIDIA put，因为后者可能等待已启动的回调。若回调先清空页表，解除固定直接结束区域生命期。成功取页增加的计数由成功 put 或失效回调归还。 [主动释放及锁][k-free] · [回调路径][k-callback]
- **进程派生。** `ioctl()` 与 `mmap()` 检查发起 `open()` 的线程组。大多数构建还能通过 `VM_DONTCOPY` 禁止子进程继承已有映射。专有 NVIDIA 驱动构建在 Linux 6.15 及以后可能无法设置该标志，应查询 `GDR_ATTR_VMA_INHERITED_ON_FORK` 或 `/proc/driver/gdrdrv/params`。 [线程组判断][k-open] · [内核兼容条件][k-fork] · [模块参数查询][k-proc]

## 驱动调用的 GPU 接口清单

| NVIDIA 内核接口 | 在哪里调用 | 输入和作用 |
| --- | --- | --- |
| `nvidia_p2p_get_pages()` | `__gdrdrv_pin_buffer()` | 输入旧版 token、对齐的显存地址和长度、回调及其参数，输出 `page_table`。非持久模式下回调参数指向当前 `mr` |
| `nvidia_p2p_get_pages_persistent()` | `__gdrdrv_pin_buffer()` | 输入对齐地址、长度和 NVIDIA 标志，输出持久页表。支持时可传 `NVIDIA_P2P_FLAGS_FORCE_BAR1_MAPPING` |
| `nvidia_p2p_put_pages()` | `gdr_free_mr_unlocked()` | 用原 token、对齐地址和页表解除旧接口取得的固定引用 |
| `nvidia_p2p_put_pages_persistent()` | `gdr_free_mr_unlocked()` | 用对齐地址和页表解除独立持久接口取得的引用。此处释放标志为 `0` |
| `nvidia_p2p_free_page_table()` | `gdrdrv_get_pages_free_callback()` | NVIDIA 发起撤销时释放它返回的页表对象，此分支不再对同一份页表重复 put |

[取页接口调用][k-pin] · [正常释放调用][k-free] · [回调释放调用][k-callback] · [NVIDIA 接口定义与约定][nvidia-rdma]

`nvidia_p2p_cap_persistent_pages` 是某些旧驱动暴露的能力变量。页表结构、版本宏和 `physical_address` 是驱动接口返回的数据与校验条件。Linux 的 `copy_from_user()`、`copy_to_user()`、`io_remap_pfn_range()` 和 `unmap_mapping_range()` 分别负责参数传递、建立和撤销 CPU 映射。CUDA 用户态 `cu*` 接口的具体调用另见 [DMA-BUF 后端](02-dmabuf.md)。

[k-header]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L237-L272
[k-build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/Makefile#L25-L82
[k-dummy]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/nv-p2p-dummy.c#L23-L117
[k-init]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1872-L1975
[devnode]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/scripts/gdrdrv_devnode.sh
[k-proc]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1750-L1859
[k-open]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L466-L658
[k-ioctl]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1360-L1433
[k-vmaclose]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1438-L1467
[u-struct]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi_internal.h#L62-L97
[u-cb]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L470-L491
[k-struct]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L370-L462
[k-lookup]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L663-L716
[k-callback]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L731-L751
[k-handle]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L765-L791
[k-pin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L796-L970
[k-pin-v2]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1057-L1104
[k-unpin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L975-L1008
[k-free]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L564-L615
[k-persistent]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L481-L505
[k-param]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L325-L347
[k-req]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1271-L1337
[k-mmap]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1586-L1746
[k-remap]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1480-L1581
[k-fork]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L94-L105
[driver-abi]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.h#L29-L43
[u-pin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L357-L441
[u-pin-flags]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L85-L110
[u-map]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L570-L635
[nvidia-rdma]: https://docs.nvidia.com/cuda/gpudirect-rdma/index.html

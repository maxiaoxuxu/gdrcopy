# GDRCopy 源码分析

> **分析基线**为 `maxiaoxuxu/gdrcopy` 的 [`0d85ee3`](https://github.com/maxiaoxuxu/gdrcopy/commit/0d85ee38d696495592c1d589ab42e021d35cda61)。该提交的用户态库和 `gdrdrv` 模块版本为 **2.7**。源码链接固定到分析基线或表中对应的上游版本。

## 目录

1. [显存的两个地址与版本范围](#1-显存的两个地址与版本范围)
2. [后端选择与接口分派](#2-后端选择与接口分派)
3. [字符设备后端](#3-字符设备后端)
4. [DMA-BUF 后端](#4-dma-buf-后端)
5. [CPU 复制与同步](#5-cpu-复制与同步)
6. [构建与验证](#6-构建与验证)

## 1. 显存的两个地址与版本范围

应用用 `cuMemAlloc()` 分配显存后得到 GPU 虚拟地址 `device_ptr`。GDRCopy 再为同一块显存建立进程内的 CPU 虚拟地址 `cpu_ptr`。GPU 内核和 CPU 应用线程分别通过自己的地址访问底层显存。

![两个虚拟地址访问同一块显存](figures/01-addresses.svg)

**图 1　同一块显存的两个访问地址。**

| 调用阶段 | 应用传入什么 | 返回什么或执行什么 |
| --- | --- | --- |
| `gdr_open()` | 无显式参数 | 根据当前进程的运行环境选择后端，返回 `gdr_t` |
| `gdr_pin_buffer_v2()` | GPU 地址 `device_ptr`、长度、固定标志 | 固定显存范围并返回公共句柄 `gdr_mh_t` |
| `gdr_map_v2()` | 公共句柄、长度、映射标志 | 建立 CPU 映射，返回 CPU 指针 `cpu_ptr` |
| `gdr_copy_*_mapping()` | 公共句柄、CPU 映射指针、主机缓冲区指针、长度 | CPU 执行读写。同一块缓冲区通常固定、映射一次，再复制多次 |
| `gdr_unmap()` → `gdr_unpin_buffer()` → `gdr_close()` | 映射的 CPU 基址和长度、相应句柄 | 依次撤销 CPU 映射、解除固定并关闭库句柄 |

[公共接口与参数][public] · [复制入口][copy-entry] · [NVIDIA 显存访问机制][nvidia-rdma]

### 版本范围

| 源码快照 | 映射路径 | 对照源码时看什么 |
| --- | --- | --- |
| [上游 v2.5.2][source-252] | `gdr_open()` 打开 `/dev/gdrdrv` | `gdr_pin_buffer()`、`gdr_pin_buffer_v2()`、`gdr_map()`、`gdr_map_v2()`、`gdr_unmap()`、`gdr_unpin_buffer()` 以及两条基本 CPU 复制接口均已存在。NVIDIA 的传统取页和持久取页两条内核分支也已存在 |
| [上游 v2.6][source-26] | 新增 DMA-BUF `mmap()`，同一套应用接口可以进入两种后端 | 新增 `GDR_ATTR_USING_DMA_BUF_MMAP` 与 `GDRCOPY_USE_DMABUF_MMAP=1`。设备检查使用 [`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED`][cuda-device-26] |
| [上游 v2.7][source-27]、本文分析基线 `0d85ee3` | 保留两种后端，设备检查改用 `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED` | 新增 `gdr_copy_to_mapping_v2()`、`gdr_copy_from_mapping_v2()`、`gdr_copy_fence()` 与 `GDR_ATTR_VMA_INHERITED_ON_FORK` |

`gdr_pin_buffer_v2()` 中的 `v2` 指函数的第二版接口，上游 2.5 已引入。阅读 2.5.x 源码时可直接进入 [字符设备后端](#3-字符设备后端)。本文 [DMA-BUF 后端](#4-dma-buf-后端) 的实现细节按 2.7 基线。 [v2.5.2 公共头文件][header-252] · [v2.5.2 内核取页][pages-252] · [版本变更记录][release-history]

## 2. 后端选择与接口分派

![2.6 起 gdr_open 优先选择字符设备并在初始化失败时尝试 DMA-BUF](figures/05-backend-choice.svg)

**图 2　`gdr_open()` 的后端选择。**

- **默认顺序。** 先打开 `/dev/gdrdrv` 并检查接口版本。设备节点无法访问、版本查询失败或库与模块不兼容时，才尝试 DMA-BUF。
- **强制使用 DMA-BUF。** 设置 `GDRCOPY_USE_DMABUF_MMAP=1` 可跳过字符设备。
- **选择的有效范围。** 后端保存在当前 `gdr_t` 的 `g->cache_backend` 中，后续固定与映射都按此分派。某块缓冲区固定失败时，库不会为它改用另一个后端。

| 比较项 | `gdrdrv` 字符设备 | DMA-BUF `mmap()` |
| --- | --- | --- |
| 依赖 | NVIDIA GPU 驱动、匹配的 `gdrdrv.ko`、设备节点访问权限 | CUDA 驱动接口至少 13.3，且目标 GPU 支持 DMA-BUF CPU 映射 |
| 固定阶段得到什么 | NVIDIA 内核模块返回显存页表 | CUDA 用户态驱动导出 Linux DMA-BUF 文件描述符 |
| `mmap()` 映射什么 | 字符设备，文件偏移编码区域句柄 | 导出的 `dma_buf_fd`，文件偏移取 `page_offset` |
| 持久性与缓存属性 | 固定可分为持久和非持久模式，映射时按平台和请求确定 CPU 页属性 | 固定为持久模式，缓存属性由 CUDA 驱动在导出时确定 |

[初始化与后端选择][open] · [固定分派][pin-dispatch] · [映射分派][map-dispatch] · [持久模式判定][k-persistent]

**与 GPUDirect RDMA 的关系。** GDRCopy 两条路径最终都建立 CPU 映射，由 CPU 应用线程读写。使用 DMA-BUF 的 GPUDirect RDMA 路径可以把描述符交给 `ibv_reg_dmabuf_mr()` 进行网卡侧内存注册，随后由网卡直接访问显存。 [NVIDIA GPUDirect RDMA 说明][nvidia-rdma] · [网卡内存注册][rdma-verbs]

## 3. 字符设备后端

### 3.1 模块注册与内核入口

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

### 3.2 地址、句柄与区域记录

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

### 3.3 固定显存并取得 NVIDIA 页表

![固定显存时从应用、用户库和 gdrdrv 到 NVIDIA 驱动取页](figures/02-pin-kernel.svg)

**图 3　从 GDRCopy 用户库进入 NVIDIA 内核取页接口。** [用户库固定路径][u-pin] · [取页与返回句柄][k-pin]

1. **用户层封装控制命令。** `gdr_pin_buffer_v2()` → `gdr_pin_buffer_internal()` → `gdr_pin_buffer_gdrdrv()`。驱动接口版本达到 2.5 时走 `GDRDRV_IOC_PIN_BUFFER_V2`。旧版驱动使用旧控制命令，只接受默认固定标志。本提交的用户库在新版驱动上也会将旧公开接口 `gdr_pin_buffer()` 转成 v2 控制命令，旧式 token 因而只在旧控制命令路径传递。 [用户库调用链][u-pin] · [版本常量][driver-abi]
2. **驱动按 GPU 页对齐范围。** `mr->va = align_down(addr, 64 KiB)`，`mr->mapped_size = align_up(addr + size, 64 KiB) - mr->va`，`mr->offset = addr - mr->va`。先初始化 `mr` 和读写信号量，再持写锁调用 NVIDIA 接口，以免取页刚完成时失效回调先改动区域。 [对齐、锁及调用][k-pin]
3. **选择持久或回调模式。** `gdr_use_persistent_mapping()` 同时检查模块参数 `use_persistent_mapping` 和 NVIDIA 驱动能力。模块参数默认是 `1`。实际调用取决于编译时 NVIDIA 头文件暴露的接口。 [模块参数][k-param] · [持久能力][k-persistent]
4. **验证和发布。** 取页成功后记录 `page_table` 并增加驱动取页计数。检查 NVIDIA 页表版本，虽然代码能识别 4、64、128 KiB 枚举，当前映射实现只接受 **64 KiB**。完成后分配 handle，插入链表，再把 handle 返回给用户库。控制命令的结果拷贝失败时，会撤销已创建的内核区域。 [页表校验和发布][k-pin] · [返回失败的回收][k-pin-v2]

| 实际路径 | 如何选中 | 给 NVIDIA 的回调与释放配对 |
| --- | --- | --- |
| 独立持久接口 | `NVIDIA_P2P_CAP_GET_PAGES_PERSISTENT_API` 可用，且持久模式开启 | `nvidia_p2p_get_pages_persistent()` 无回调参数，配对 `nvidia_p2p_put_pages_persistent()` |
| 旧式持久接口 | 缺少独立接口，但有 `NVIDIA_P2P_CAP_PERSISTENT_PAGES` 且 `nvidia_p2p_cap_persistent_pages` 为真，模块参数开启 | 旧接口 `nvidia_p2p_get_pages()` 传 `NULL` 回调，配对 `nvidia_p2p_put_pages()` |
| 非持久接口 | 模块参数关闭，或相关持久能力不可用 | `nvidia_p2p_get_pages()` 注册 `gdrdrv_get_pages_free_callback` 和 `mr`。正常解除固定用 `nvidia_p2p_put_pages()`，NVIDIA 发起失效时由回调释放页表 |

指定 `GDR_PIN_FLAG_FORCE_PCIE` 还要求模块支持持久模式、构建头文件存在 `NVIDIA_P2P_FLAGS_FORCE_BAR1_MAPPING`，并且实际设备能提供所请求的窗口。公开头文件列出的条件包括编译与运行时 NVIDIA 驱动 R570 或更新。 [取页分支与标志][k-pin] · [释放分支][k-free] · [公开标志说明][u-pin-flags] · [NVIDIA API 变更][nvidia-rdma]

### 3.4 从物理页建立 CPU 映射

![内核句柄查找 NVIDIA 页表并映射到连续的 CPU 虚拟地址](figures/03-map-kernel.svg)

**图 4　驱动将物理页段拼接成连续的 CPU 虚拟地址。** 页帧号 `PFN` 由 NVIDIA 返回的物理地址按 Linux 主机页大小换算。 [用户态 map][u-map] · [内核 map][k-mmap] · [Linux 重映射调用][k-remap]

1. **文件偏移用于传 handle。** 用户态把 `size` 按主机页向上取整，把 `handle << g->page_shift` 作为文件偏移。Linux 把字节偏移换算为主机页单位，存入 `vma->vm_pgoff`。驱动用它取回 `handle`。例如主机页是 4 KiB，handle 为 `0x20`，传入的字节偏移就是 `0x20000`，回到驱动时 `vm_pgoff` 是 `0x20`。这些 handle 对应的文件区间避免相互重叠，失效时可按文件区间定位。 [偏移编码][u-map] · [句柄分配][k-handle]
2. **检查显存和进程。** 驱动检查调用进程、是否已映射、是否收到回调、是否有有效页表、长度是否超出页表覆盖范围。特别注意，固定时允许把起始地址向下对齐以覆盖请求范围，但 `gdrdrv_mmap()` 会拒绝 `mr->offset != 0`。应用若要访问显存中的非对齐子区间，应从对齐地址固定和映射，再在 CPU 指针上加上子区间偏移。 [对齐和页表检查][k-mmap]
3. **选择 CPU 页属性。** 先采用通过审核的显式请求。默认优先选择可缓存映射，其次检查平台是否要求 Device 映射，末尾使用写合并映射。可缓存判断先看平台能力，再检查首个页帧是否是系统内存，或在兼容页表版本下检查 `NVIDIA_P2P_PAGE_TABLE_FLAGS_CPU_CACHEABLE`。Arm64 平台初始化时允许进一步检测缓存能力，并针对特定 BlueField-3 根设备设置 Device 映射要求。 [平台能力][k-init] · [页属性检查][k-struct] · [显式请求判断][k-req] · [默认顺序][k-mmap]
4. **把物理页落到 CPU 地址空间。** `gdrdrv_mmap()` 扫描 `pages[p]->physical_address`。每当相邻页刚好相差 64 KiB，就合并成同一段。驱动把每段接到相邻 CPU 虚拟地址，单段长度取剩余映射大小与连续段长度中的较小值。`gdrdrv_remap_gpu_mem()` 设定 `vm_page_prot`，将 `paddr >> PAGE_SHIFT` 传给 Linux 的 `io_remap_pfn_range()` 或兼容分支的 `remap_pfn_range()`。在特定 x86 页属性表（PAT）条件下，不覆盖整个虚拟区间的连续段还会按主机页拆开调用。 [扫描与映射循环][k-mmap] · [页保护与主机页分段][k-remap]

图 4 的完整地址换算如下。三页共 192 KiB，CPU 虚拟首地址为 `V`。

| remap 次序 | 物理地址范围，右端不含 | CPU 虚拟地址范围，右端不含 | 4 KiB 主机页下起始 PFN |
| --- | --- | --- | --- |
| 第一段 | `[0x100000, 0x120000)` | `[V, V + 128 KiB)` | `0x100` |
| 第二段 | `[0x300000, 0x310000)` | `[V + 128 KiB, V + 192 KiB)` | `0x300` |

[物理段合并与虚拟地址递增][k-mmap]

### 3.5 解除固定与失效回调

![主动解除固定与 NVIDIA 非持久映射失效回调的两条路径](figures/04-cleanup.svg)

**图 5　正常释放与 NVIDIA 主动失效。** [回调与计数][k-callback] · [解除固定与释放][k-free]

- **正常清理。** 应用停止 CPU 与 GPU 对缓冲区的访问后，按 `gdr_unmap()` → `gdr_unpin_buffer()` 执行。虚拟内存区域（VMA）的关闭回调清空 `mr->vma` 和 `cpu_mapping_type`。解除固定先从 `mr_list` 移除区域，若尚有映射则撤销，再调用对应的 NVIDIA put 接口。随后可调用 `gdr_close()` 和 CUDA 分配器的释放接口。 [VMA 关闭][k-vmaclose] · [解除固定][k-unpin] · [释放配对][k-free]
- **NVIDIA 主动使映射失效。** 非持久映射期间，CUDA 分配释放等事件可能让 NVIDIA 驱动调用先前注册的回调。回调持有 `mr->sem` 写锁，设置 `cb_flag = 1`，调用 `nvidia_p2p_free_page_table()`，通过 `unmap_mapping_range()` 撤销现有 CPU 页表项，将 `mr->page_table` 清空。应用仍要清理自己的映射与句柄。`gdr_get_callback_flag()` 通过 `GET_CB_FLAG` 查询内核标志，检查和访问之间仍需由应用管理缓冲区生命周期。 [撤销映射][k-struct] · [回调实现][k-callback] · [用户查询][u-cb]
- **回调与主动 unpin 竞争。** 主动释放发现区域还有页表时，会先放开 `mr->sem` 再调用 NVIDIA put，因为后者可能等待已启动的回调。若回调先清空页表，解除固定直接结束区域生命期。成功取页增加的计数由成功 put 或失效回调归还。 [主动释放及锁][k-free] · [回调路径][k-callback]
- **进程派生。** `ioctl()` 与 `mmap()` 检查发起 `open()` 的线程组。大多数构建还能通过 `VM_DONTCOPY` 禁止子进程继承已有映射。专有 NVIDIA 驱动构建在 Linux 6.15 及以后可能无法设置该标志，应查询 `GDR_ATTR_VMA_INHERITED_ON_FORK` 或 `/proc/driver/gdrdrv/params`。 [线程组判断][k-open] · [内核兼容条件][k-fork] · [模块参数查询][k-proc]

### 3.6 NVIDIA 内核接口速查

| NVIDIA 内核接口 | 在哪里调用 | 输入和作用 |
| --- | --- | --- |
| `nvidia_p2p_get_pages()` | `__gdrdrv_pin_buffer()` | 输入旧版 token、对齐的显存地址和长度、回调及其参数，输出 `page_table`。非持久模式下回调参数指向当前 `mr` |
| `nvidia_p2p_get_pages_persistent()` | `__gdrdrv_pin_buffer()` | 输入对齐地址、长度和 NVIDIA 标志，输出持久页表。支持时可传 `NVIDIA_P2P_FLAGS_FORCE_BAR1_MAPPING` |
| `nvidia_p2p_put_pages()` | `gdr_free_mr_unlocked()` | 用原 token、对齐地址和页表解除旧接口取得的固定引用 |
| `nvidia_p2p_put_pages_persistent()` | `gdr_free_mr_unlocked()` | 用对齐地址和页表解除独立持久接口取得的引用。此处释放标志为 `0` |
| `nvidia_p2p_free_page_table()` | `gdrdrv_get_pages_free_callback()` | NVIDIA 发起撤销时释放它返回的页表对象，此分支不再对同一份页表重复 put |

[取页接口调用][k-pin] · [正常释放调用][k-free] · [回调释放调用][k-callback] · [NVIDIA 接口定义与约定][nvidia-rdma]

## 4. DMA-BUF 后端

### 4.1 加载 CUDA 驱动与探测能力

DMA-BUF 是 Linux 的缓冲区共享机制。此处由 NVIDIA 的 CUDA 用户态驱动把显存范围导出为文件描述符，GDRCopy 再用该描述符建立 CPU 映射。 [GDRCopy 后端说明][upstream-dmabuf] · [NVIDIA CUDA 导出接口][cuda-export]

`gdr_cuda_ftable_init()` 使用 `dlopen("libcuda.so", RTLD_LAZY)` 加载用户态 CUDA 驱动，用 `dlsym()` 找到 `cuDriverGetVersion` 与 `cuGetProcAddress`。最低版本值是 `13030`，也就是 CUDA 驱动接口 13.3。函数表按这个版本请求其余 12 个操作函数，因此实际使用的 CUDA 版本以驱动报告为准。成功后 `gdr_cuda_init()` 调 `cuInit(0)`，维护函数表引用计数。`gdr_open()` 枚举的是进程可见 GPU，遇到第一个报告支持 `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED` 的设备即通过该检查。固定时仍需验证缓冲区归属的 GPU。 [动态加载与版本门槛][cuda-loader] · [设备枚举与属性][cuda-device]

### 4.2 导出文件描述符

![CUDA 将设备地址范围导出为文件描述符，Linux 将描述符映射为 CPU 指针](figures/06-dmabuf-map.svg)

**图 6　从 CUDA 设备地址到 CPU 指针。** 固定阶段进入 `gdr_pin_buffer_dmabuf()`，映射阶段进入 `gdr_map_dmabuf()`。 [导出实现][pin-dmabuf] · [映射实现][map-dmabuf]

1. **对齐导出范围。** 使用 `g->page_size` 与 `g->page_mask`。计算 `aligned_ptr = align_down(addr, host_page_size)`、`offset = addr - aligned_ptr`、`aligned_size = align_up(size + offset, host_page_size)`。CUDA 要求导出地址与长度按主机页对齐，并覆盖一段实际存在且满足导出条件的分配。这里的页大小取自 Linux `sysconf(_SC_PAGESIZE)`。 [主机页初始化][open] · [对齐计算][pin-dmabuf] · [CUDA 参数约束][cuda-export]
2. **定位目标 GPU。** `cuPointerGetAttribute(..., CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, aligned_ptr)` 得到设备序号。通过 `cuDeviceGet()` 转为 `CUdevice`，再检查该 GPU 的 `CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED`。如果目标设备的属性没打开，固定返回 `ENOTSUP`，即使另一张 GPU 曾使 `gdr_open()` 成功。 [设备识别及失败路径][pin-dmabuf] · [设备属性检查][cuda-device]
3. **确定预期缓存属性。** GDRCopy 用 `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES` 判断是否按一致性平台处理。查询失败时按非一致性处理。默认情况下一致性平台记为 `GDR_MAPPING_TYPE_CACHING`，其他平台记为 `GDR_MAPPING_TYPE_WC`。若传 `GDR_PIN_FLAG_FORCE_PCIE`，向 CUDA 传 `CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE`，并记为 `WC`。CUDA 在支持条件满足时提供 PCI Express BAR1 路径。 [属性与导出标志][pin-dmabuf] · [一致性查询][cuda-device] · [CUDA 标志语义][cuda-export]
4. **准备当前线程的 CUDA 上下文。** `cuCtxGetCurrent()` 返回空时，才临时保留目标 GPU 的主上下文并将其设置为当前上下文。导出或错误退出后，临时上下文会被清除并释放引用。当前线程已有上下文时沿用原上下文，因此调用方应为所操作的分配建立正确的 CUDA 上下文。 [上下文使用与清理][pin-dmabuf]
5. **导出并保存。** `cuMemGetHandleForAddressRange()` 的句柄类型为 `CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD`，通过 `&dma_buf_fd` 写回 Linux 文件描述符。库保存到 `mh->backend.dmabuf_memh`，同时记录 `va`、`page_offset`、`mapped_size`、`page_size` 和预期映射类型。此时外层 `mh->mapping_type` 仍为 `GDR_MAPPING_TYPE_NONE`。 [导出与结构赋值][pin-dmabuf]

### 4.3 建立映射并关闭描述符

`gdr_map_dmabuf()` 使用 `mmap(NULL, rounded_size, PROT_READ | PROT_WRITE, MAP_SHARED, dma_buf_fd, page_offset)`。映射到 CPU 地址空间的权限由调用参数和底层映射共同决定，缓存属性由 CUDA 驱动导出的映射决定。成功后 GDRCopy 将本次 CPU 地址和长度保存在 `cpu_mapped_va`、`cpu_mapped_len`，更新 `mh->mapping_type` 和计数。`gdr_get_info_v2()` 从用户态记录读出信息。 [map 和状态更新][map-dmabuf] · [查询信息][dmabuf-info]

- **映射类型检查。** 默认请求采用导出类型。显式请求必须与导出类型一致，`DEVICE` 无法匹配当前只记录 `WC` 或 `CACHING` 的导出逻辑。若检查时 `mmap()` 已成功，库会撤销映射后返回 `EINVAL`。应用应在返回成功后再使用输出指针。 [显式请求判断][map-dmabuf]
- **文件偏移检查。** 该实现把 `page_offset` 直接作为字节偏移传给 `mmap()`，非零页内偏移无法满足主机页对齐要求。需要访问非对齐子区间时，先映射对齐范围，再在 CPU 指针上加子区间偏移。 [偏移传递][map-dmabuf] · [Linux mmap 参数][linux-mmap]

**释放顺序。** `gdr_unmap()` 用返回的 CPU 基址、原映射长度调用 `munmap()`，清空映射状态。`gdr_unpin_buffer()` 关闭该范围的文件描述符并释放句柄，源码也会尝试清理该句柄仍保留的 CPU 映射。`gdr_close()` 解除剩余固定并减少 CUDA 函数表的引用计数，最后一个引用关闭时才卸载动态库。对每个固定范围都会持有一个描述符，批量长期固定时受进程文件描述符额度约束。该后端报告持久映射模式，回调标志固定为 `0`，计时字段为 `0`。`gdr_driver_get_version()` 直接查询 `gdrdrv` 文件描述符，调用前应先确认本句柄使用字符设备后端。 [unmap][u-unmap] · [unpin 和回调标志][u-unpin] · [关闭顺序][u-close] · [版本和属性读取][u-attrs]

### 4.4 CUDA 驱动接口速查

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

## 5. CPU 复制与同步

### 5.1 映射属性与访问方式

| 属性 | CPU 侧含义 | 对应参数与适用条件 |
| --- | --- | --- |
| 写合并 `GDR_MAPPING_TYPE_WC` | CPU 可合并相邻写入，提高向设备窗口顺序写入的效率。经 PCI Express 读回的表现依赖平台，常比顺序写入差 | `gdr_map_v2(..., GDR_MAP_FLAG_REQ_WC_MAPPING)`，测试参数 `-M wc`。字符设备后端要求平台允许，DMA-BUF 要求导出的类型为 `WC` |
| 可缓存 `GDR_MAPPING_TYPE_CACHING` | CPU 可以通过缓存读写显存，使用具备一致性能力的平台及合适分配 | `GDR_MAP_FLAG_REQ_CACHE_MAPPING`，测试用 `-M cache`。默认是否选中取决于页和平台条件 |
| 设备内存 `GDR_MAPPING_TYPE_DEVICE` | 使用体系结构的设备内存属性，库走适配该属性的读写代码，处理访问宽度与对齐 | `GDR_MAP_FLAG_REQ_DEVICE_MAPPING`，测试用 `-M device`。该字符设备分支用于驱动标记为必须这样映射的平台 |
| 默认请求 | 由后端选择并报告实际属性 | `GDR_MAP_FLAG_DEFAULT`，测试用 `-M default`。用 `gdr_get_info_v2()` 查看最终的 `mapping_type` |

`GDR_PIN_FLAG_FORCE_PCIE` 在固定阶段请求通过 GPU 的 PCI Express BAR1 窗口访问显存。`GDR_MAP_FLAG_REQ_WC_MAPPING` 在映射阶段请求 CPU 写合并属性。测试时用 `gdrcopy_copylat -P -M default` 可以单独请求前者。属性 `GDR_ATTR_SUPPORT_PIN_FLAG_FORCE_PCIE` 可检查后端是否具备对应入口，具体设备和分配仍可能拒绝请求。 [映射请求定义][public] · [内核属性限制][k-req] · [DMA-BUF 属性决定][dmabuf-align] · [测试参数][copylat-options]

### 5.2 复制方向、CPU 指令与屏障

![CPU 执行主机缓冲区到显存映射的复制和反向读回](figures/08-copy-directions.svg)

**图 7　两种后端共用同一组 CPU 读写接口。** [读写入口与屏障接口][copy-entry]

- 写合并路径先处理头部对齐，再按可用且启用的 16、32、64 字节访问实现复制中间段，末尾处理剩余数据。x86 上有 SSE、AVX 系列和部分 CPU 支持的 `MOVDIR64B` 写实现。Arm64 有成对访问、NEON 和可用时的 64 字节访问。选择受编译支持、运行时探测、方向、标志和地址对齐影响。[CPU 特性探测][cpu-probe] · [写与读分支][copy-write] · [读实现][copy-read]
- 默认复制标志启用相应的优化和写屏障，按映射类型决定是否执行专用写屏障，混合映射时可能执行完整屏障。`GDR_COPY_FLAG_READ_FENCE` 是显式读屏障标志，可通过 `gdr_copy_from_mapping_v2()` 请求。`gdr_copy_fence()` 也可在多次访问之间按标志执行 CPU 屏障。部分读回实现使用非暂存写指令向主机缓冲区存数据，写屏障也可用于这个方向。 [默认标志][copy-flags] · [屏障选择][copy-entry]
- 应用负责交接 GPU 与 CPU 的访问权。GPU 写完再交给 CPU 读取，可以先等待对应 CUDA 流完成。CPU 写完再提交要消费数据的 GPU 工作，应按映射类型保持正确的 CPU 写入顺序，再通过合适的 CUDA 工作提交或同步接口建立次序。复制函数没有 CUDA 流参数，已经在运行的 GPU 内核对数据完整性与顺序的观察，需要另外设计同步协议。 [公共头文件的同步约定][copy-flags] · [NVIDIA 内存排序说明][nvidia-sync]

## 6. 构建与验证

### 6.1 构建并选择后端

以下命令从仓库根目录运行。测试程序使用 CUDA 工具包的头文件及链接环境。运行时需要匹配的 NVIDIA 驱动和对目标 GPU 的访问权限。按实际安装位置设置 `cuda_dir`。 [构建目标][build] · [测试链接选项][test-build]

#### 字符设备后端

```bash
cuda_dir=/usr/local/cuda
make CUDA="$cuda_dir" all

# 如有多套 NVIDIA 驱动源码，可在构建驱动时指定正确的一套
# make driver NVIDIA_SRC_DIR=/usr/src/nvidia-<version>/nvidia
sudo ./insmod.sh

ls -l /dev/gdrdrv
cat /proc/driver/gdrdrv/params

export LD_LIBRARY_PATH="$PWD/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset GDRCOPY_USE_DMABUF_MMAP
GDRCOPY_ENABLE_LOGGING=1 GDRCOPY_LOG_LEVEL=2 \
  ./tests/gdrcopy_sanity -d 0 -t data_validation_v2_cumemalloc
```

`make all` 构建内核模块、用户库与测试。内核模块还需要目标 Linux 的内核构建目录、匹配的 NVIDIA 驱动源码和头文件。`insmod.sh` 会卸载现有 `gdrdrv` 后加载当前构建，且用 `use_persistent_mapping=1` 请求持久模式。在专门的非持久测试环境中，已有模块停止使用并卸载后，可以用下面两条命令加载并创建设备节点。 [根构建目标][build] · [模块编译依赖][driver-build] · [加载脚本][load] · [参数与回调][k-persistent]

```bash
sudo insmod ./src/gdrdrv/gdrdrv.ko use_persistent_mapping=0
sudo ./scripts/gdrdrv_devnode.sh create
cat /proc/driver/gdrdrv/params
```

用日志的 `Using gdrdrv backend` 或 `gdr_get_attribute(g, GDR_ATTR_USING_DMA_BUF_MMAP, …)` 的输出 `0` 确认选中字符设备。测试非持久释放路径可在参数显示 `Use persistent mapping: no` 时运行 `gdrcopy_sanity -t invalidation_access_after_free_cumemalloc`，该测试安装异常处理函数并检查提前释放显存后的行为。 [选择代码][open] · [失效测试][test-invalidation]

#### DMA-BUF 后端

```bash
cuda_dir=/usr/local/cuda
make CUDA="$cuda_dir" exes
export LD_LIBRARY_PATH="$PWD/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

GDRCOPY_USE_DMABUF_MMAP=1 GDRCOPY_ENABLE_LOGGING=1 GDRCOPY_LOG_LEVEL=2 \
  ./tests/gdrcopy_sanity -d 0 -t data_validation_v2_cumemalloc

GDRCOPY_USE_DMABUF_MMAP=1 ./tests/gdrcopy_copylat -d 0 -s 65536 -M default
```

`make exes` 构建用户库和测试程序。`make lib` 只构建用户库。`gdr_open()` 的日志应显示 `Using dma-buf backend`，同一属性查询应返回 `1`。 [构建目标][build] · [运行属性][attributes]

### 6.2 准备显存

| 两类 CUDA 分配方式 | 初始化及分配路径 | 释放顺序与使用条件 |
| --- | --- | --- |
| 普通设备显存 | `cuInit()` → `cuDeviceGet()` → `cuDevicePrimaryCtxRetain()` → `cuCtxSetCurrent()` → `cuMemAlloc()`。测试用 `cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS)` 给整个 CUDA 分配设置同步内存操作属性 | 额外申请对齐余量，保存原分配地址用于 `cuMemFree()`。普通设备显存是两个后端的主要入门路径 |
| CUDA 虚拟内存管理 | 测试先查询 `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED`，设置 `allocFlags.gpuDirectRDMACapable = 1`，用 `cuMemGetAllocationGranularity()` 算粒度，再调用 `cuMemAddressReserve()` → `cuMemCreate()` → `cuMemMap()` → `cuMemSetAccess()` | GDRCopy 解映射并解除固定后，依次 `cuMemUnmap()`、`cuMemRelease()`、`cuMemAddressFree()`。CUDA 导出还要求虚拟地址区间有完整底层映射，分配位置及属性满足文档条件 |

CUDA 的 `cuMemMap()` 将底层分配绑定到 CUDA 虚拟地址。`gdr_map_v2()` 在随后为应用建立 CPU 映射。 [普通显存分配][alloc-regular] · [虚拟内存分配与释放][alloc-vmm] · [CUDA 导出对分配的要求][cuda-export]

建议使用单个分配中对齐的范围。字符设备后端以 64 KiB GPU 页为固定粒度，DMA-BUF 导出以主机页粒度对齐。对于常见的 4 KiB 或 64 KiB 主机页，可以给普通分配多留 `GPU_PAGE_SIZE - 1` 字节，从中选择按 64 KiB 对齐的起点，确保所需的对齐范围仍由同一个 CUDA 分配覆盖。避免直接以 CUDA 统一管理内存，或以两个碰巧相邻的分配作为一个固定范围。 [GPU 页定义与公开限制][gdrcopy-limits] · [测试分配方式][alloc-regular] · [DMA-BUF 对齐实现][dmabuf-align]

### 6.3 双向读写示例

示例使用第一个可见 GPU。CPU 先写入一个值，由 CUDA 读回校验。CUDA 再写另一个值并同步，由 CPU 从映射读回。程序还打印实际后端、映射属性和页大小。

![GPU 与 CPU 在各自对齐基址上加 128 字节后访问同一处显存](figures/07-subrange.svg)

**图 8　子区间访问。** 在两侧的对齐基址上都加 128 字节，再复制 4 字节。解除映射仍传 `cpu_base` 与原映射长度，释放显存仍传 `allocation`。

<details>
<summary>展开完整示例 gdr_roundtrip.c</summary>

将示例保存为 `gdr_roundtrip.c`。

```c
#include <cuda.h>
#include <gdrapi.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define TRY(call)                                                        \
    do {                                                                 \
        int status = (call);                                             \
        if (status != 0) {                                               \
            fprintf(stderr, "%s failed with status %d\n", #call, status); \
            goto cleanup;                                                \
        }                                                                \
    } while (0)

static void check_cleanup(int status, const char *name, int *result)
{
    if (status != 0) {
        fprintf(stderr, "%s failed with status %d\n", name, status);
        *result = EXIT_FAILURE;
    }
}

int main(void)
{
    const size_t span = GPU_PAGE_SIZE;
    const size_t offset = 128;
    unsigned int sync_memops = 1;
    CUdevice device;
    CUcontext context = NULL;
    CUdeviceptr allocation = 0;
    CUdeviceptr device_ptr;
    gdr_t g = NULL;
    gdr_mh_t handle = {0};
    bool pinned = false;
    bool mapped = false;
    void *cpu_base = NULL;
    int using_dmabuf;
    gdr_info_v2_t info;
    const char *type_name;
    const uint32_t cpu_value = 0x12345678;
    const uint32_t cuda_value = 0xAABBCCDD;
    uint32_t result_from_cuda = 0;
    uint32_t result_from_cpu = 0;
    int result = EXIT_FAILURE;

    TRY(cuInit(0));
    TRY(cuDeviceGet(&device, 0));
    TRY(cuDevicePrimaryCtxRetain(&context, device));
    TRY(cuCtxSetCurrent(context));
    TRY(cuMemAlloc(&allocation, span + GPU_PAGE_SIZE - 1));
    TRY(cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                              allocation));
    device_ptr = (allocation + GPU_PAGE_SIZE - 1) & GPU_PAGE_MASK;

    g = gdr_open();
    if (g == NULL) {
        fprintf(stderr, "gdr_open failed\n");
        goto cleanup;
    }
    TRY(gdr_get_attribute(g, GDR_ATTR_USING_DMA_BUF_MMAP, &using_dmabuf));
    TRY(gdr_pin_buffer_v2(g, device_ptr, span, GDR_PIN_FLAG_DEFAULT, &handle));
    pinned = true;
    TRY(gdr_map_v2(g, handle, &cpu_base, span, GDR_MAP_FLAG_DEFAULT));
    mapped = true;
    TRY(gdr_get_info_v2(g, handle, &info));
    TRY(gdr_get_mapping_type_string(info.mapping_type, &type_name));
    printf("backend=%s mapping=%s page_size=%u\n",
           using_dmabuf ? "dma-buf" : "gdrdrv", type_name, info.page_size);

    char *cpu_target = (char *)cpu_base + offset;
    CUdeviceptr device_target = device_ptr + offset;

    TRY(gdr_copy_to_mapping(handle, cpu_target, &cpu_value, sizeof(cpu_value)));
    TRY(cuMemcpyDtoH(&result_from_cuda, device_target, sizeof(result_from_cuda)));

    TRY(cuMemcpyHtoD(device_target, &cuda_value, sizeof(cuda_value)));
    TRY(cuCtxSynchronize());
    TRY(gdr_copy_from_mapping_v2(handle, &result_from_cpu, cpu_target,
                                 sizeof(result_from_cpu),
                                 GDR_COPY_FLAG_DEFAULT | GDR_COPY_FLAG_READ_FENCE));
    if (result_from_cuda != cpu_value || result_from_cpu != cuda_value) {
        fprintf(stderr, "round-trip data mismatch\n");
        goto cleanup;
    }
    printf("CPU -> GPU and GPU -> CPU verified\n");
    result = EXIT_SUCCESS;

cleanup:
    if (mapped)
        check_cleanup(gdr_unmap(g, handle, cpu_base, span), "gdr_unmap", &result);
    if (pinned)
        check_cleanup(gdr_unpin_buffer(g, handle), "gdr_unpin_buffer", &result);
    if (g)
        check_cleanup(gdr_close(g), "gdr_close", &result);
    if (allocation)
        check_cleanup(cuMemFree(allocation), "cuMemFree", &result);
    if (context) {
        check_cleanup(cuCtxSetCurrent(NULL), "cuCtxSetCurrent", &result);
        check_cleanup(cuDevicePrimaryCtxRelease(device),
                      "cuDevicePrimaryCtxRelease", &result);
    }
    return result;
}
```

</details>

示例按常见的 4 KiB 或 64 KiB 主机页配置编写，从仓库根目录构建。CUDA 工具包的 stub 库只用于链接，运行时由系统 NVIDIA 驱动提供实际的 CUDA 库。CPU 和 GPU 每次只由一方访问这段数据，便于直接验证两个方向。 [测试中的参考分配与校验][alloc-regular] · [数据测试][test-data]

```bash
cuda_dir=/usr/local/cuda
make lib
cc -std=c11 -O2 -Iinclude -I"$cuda_dir/include" gdr_roundtrip.c \
  -Lsrc -L"$cuda_dir/lib64/stubs" -lgdrapi -lcuda -o gdr_roundtrip

export LD_LIBRARY_PATH="$PWD/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
env -u GDRCOPY_USE_DMABUF_MMAP ./gdr_roundtrip
GDRCOPY_USE_DMABUF_MMAP=1 ./gdr_roundtrip
```

### 6.4 测试程序与故障定位

| 要验证什么 | 操作例子 | 观察什么 |
| --- | --- | --- |
| v2 接口能否固定、映射并正确读写 | `./tests/gdrcopy_sanity -d 0 -t data_validation_v2_cumemalloc` | 数据校验是否通过，配合日志确认后端 |
| 现有显存映射上复制的时延 | `./tests/gdrcopy_copylat -d 0 -s 65536 -M default -c` | 同一次运行中观察 CPU 映射读、写时延与额外的 `cuMemcpy` 对比。固定和建立映射在复制计时循环之外 |
| 指定长度的数据带宽 | `./tests/gdrcopy_copybw -d 0 -s 1048576 -c 1048576 -M default` | 分别记录读带宽和写带宽。在多插槽系统上记录 CPU 与 GPU 的非统一内存访问（NUMA）位置 |
| 固定与解除固定的成本 | `./tests/gdrcopy_apiperf -d 0 -s 1048576 -M default` | 分开查看 pin、map、get_info、unmap、unpin 的微秒结果 |
| GPU 和 CPU 往返延迟 | `./tests/gdrcopy_pplat -h` 查看参数和本机可用模式 | 测试用 GPU 内核与 CPU 并行执行乒乓握手，与单方向复制延迟的测量范围不同 |

[数据校验用例][test-data] · [复制时延循环][test-lat] · [复制带宽参数][test-bw] · [接口成本的计时点][test-api] · [乒乓测试][test-pplat] · [NUMA 数据][test-numa]

| 看到的现象 | 优先查看 |
| --- | --- |
| `gdr_open()` 返回空 | 打开日志检查 `/dev/gdrdrv`、模块接口版本及授权。若使用 DMA-BUF，检查真实的 `libcuda.so`、CUDA 驱动版本及可见设备 |
| `gdr_open()` 成功但 pin 失败 | 记录返回码和日志。DMA-BUF 先看目标 GPU 的属性、设备上下文和导出范围。字符设备先看分配、NVIDIA 取页错误、持久模式与强制窗口标志 |
| pin 成功但 map 失败 | 查看起始地址对齐、范围长度、是否已映射、映射属性请求和失效标志。用默认映射属性先确认基本访问 |
| 一次复制很快但每次重新 pin/map 的总耗时高 | 用 `gdrcopy_apiperf` 单独量出建立和撤销映射的成本，结合应用的复用次数看摊销 |
| 写入和读回性能差异明显 | 分开记录方向、`mapping_type`、数据大小、CPU/GPU 拓扑和测试线程位置。CPU 从 PCI Express 设备窗口读取时的事务特性与写合并不同 |

[打开与选择][open] · [字符设备校验][map-kernel] · [DMA-BUF 映射检查][map-dmabuf] · [上游方向说明][copy-direction] · [NUMA 测试][test-numa]

[public]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L69-L195
[copy-entry]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1411-L1475
[nvidia-rdma]: https://docs.nvidia.com/cuda/gpudirect-rdma/index.html
[source-252]: https://github.com/NVIDIA/gdrcopy/blob/c91ad9f178e5fb729fc5b6dc62a77c3bb364d6c9/src/gdrapi.c#L124-L162
[source-26]: https://github.com/NVIDIA/gdrcopy/tree/93c606bbcaa10457cbbab93163aa446d902b983d
[cuda-device-26]: https://github.com/NVIDIA/gdrcopy/blob/93c606bbcaa10457cbbab93163aa446d902b983d/src/cuda_wrapper.c#L268-L286
[source-27]: https://github.com/NVIDIA/gdrcopy/tree/7344efbd4e0a2ba9da2183b4cc0f10a092b3ca67
[header-252]: https://github.com/NVIDIA/gdrcopy/blob/c91ad9f178e5fb729fc5b6dc62a77c3bb364d6c9/include/gdrapi.h#L68-L198
[pages-252]: https://github.com/NVIDIA/gdrcopy/blob/c91ad9f178e5fb729fc5b6dc62a77c3bb364d6c9/src/gdrdrv/gdrdrv.c#L869-L889
[release-history]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/CHANGELOG.md#L7-L24
[open]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L112-L248
[pin-dispatch]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L400-L441
[map-dispatch]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L682-L722
[k-persistent]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L481-L505
[rdma-verbs]: https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html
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
[k-struct]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L370-L462
[k-pin-v2]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1057-L1104
[k-pin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L796-L970
[k-mmap]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1586-L1746
[k-lookup]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L663-L716
[k-callback]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L731-L751
[u-pin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L357-L441
[driver-abi]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.h#L29-L43
[k-param]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L325-L347
[k-free]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L564-L615
[u-pin-flags]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L85-L110
[u-map]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L570-L635
[k-remap]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1480-L1581
[k-handle]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L765-L791
[k-req]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1271-L1337
[k-unpin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L975-L1008
[u-cb]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L470-L491
[k-fork]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L94-L105
[upstream-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L90-L140
[cuda-export]: https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html
[cuda-loader]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.c#L32-L222
[cuda-device]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.c#L224-L307
[pin-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L284-L355
[map-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L637-L680
[dmabuf-info]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L493-L506
[linux-mmap]: https://man7.org/linux/man-pages/man2/mmap.2.html
[u-unmap]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L724-L764
[u-unpin]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L443-L490
[u-close]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L250-L282
[u-attrs]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1483-L1564
[cuda-errors]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.h#L82-L97
[dmabuf-align]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L284-L348
[copylat-options]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/copylat.cpp#L71-L178
[cpu-probe]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L904-L962
[copy-write]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1109-L1252
[copy-read]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1254-L1409
[copy-flags]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L169-L203
[nvidia-sync]: https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#sync-behavior
[build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/Makefile#L50-L88
[test-build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/Makefile#L1-L60
[driver-build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/Makefile#L48-L82
[load]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/insmod.sh#L22-L54
[test-invalidation]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/sanity.cpp#L1026-L1125
[attributes]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1502-L1540
[alloc-regular]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/common.cpp#L85-L131
[alloc-vmm]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/common.cpp#L137-L326
[gdrcopy-limits]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L480-L500
[test-data]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/sanity.cpp#L569-L795
[test-lat]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/copylat.cpp#L283-L494
[test-bw]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/copybw.cpp#L69-L86
[test-api]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/apiperf.cpp#L132-L223
[test-pplat]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/pplat.cu#L794-L920
[test-numa]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L399-L475
[map-kernel]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1586-L1671
[copy-direction]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L17-L35

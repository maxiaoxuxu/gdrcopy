# 03 使用、数据复制与验证

[返回目录](README.md) · [上一章：DMA-BUF 后端](02-dmabuf.md)

- [构建和运行两种后端](#构建和运行两种后端)
- [如何准备显存](#如何准备显存)
- [同一份程序验证两种读写方向](#同一份程序验证两种读写方向)
- [复制指令、映射属性和同步](#复制指令映射属性和同步)
- [测试程序与常见现象](#测试程序与常见现象)

## 构建和运行两种后端

以下命令从仓库根目录运行。测试程序使用 CUDA 工具包的头文件及链接环境。运行时需要匹配的 NVIDIA 驱动和对目标 GPU 的访问权限。按实际安装位置设置 `cuda_dir`。 [构建目标][build] · [测试链接选项][test-build]

### 使用 gdrdrv 字符设备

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

`make all` 构建内核模块、用户库与测试。内核模块还需要目标 Linux 的内核构建目录、匹配的 NVIDIA 驱动源码和头文件。 `insmod.sh` 会卸载现有 `gdrdrv` 后加载当前构建，且用 `use_persistent_mapping=1` 请求持久模式。在专门的非持久测试环境中，已有模块停止使用并卸载后，可以用下面两条命令加载并创建设备节点。 [根构建目标][build] · [模块编译依赖][driver-build] · [加载脚本][load] · [参数与回调][driver-modes]

```bash
sudo insmod ./src/gdrdrv/gdrdrv.ko use_persistent_mapping=0
sudo ./scripts/gdrdrv_devnode.sh create
cat /proc/driver/gdrdrv/params
```

用日志的 `Using gdrdrv backend` 或 `gdr_get_attribute(g, GDR_ATTR_USING_DMA_BUF_MMAP, …)` 的输出 `0` 确认选中字符设备。取消环境变量只恢复默认优先顺序，字符设备准备失败时仍会尝试 DMA-BUF。测试非持久释放路径可在参数显示 `Use persistent mapping: no` 时运行 `gdrcopy_sanity -t invalidation_access_after_free_cumemalloc`，该测试安装异常处理函数并检查提前释放显存后的行为。 [选择代码][selection] · [失效测试][test-invalidation]

### 使用 DMA-BUF mmap

```bash
cuda_dir=/usr/local/cuda
make CUDA="$cuda_dir" exes
export LD_LIBRARY_PATH="$PWD/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

GDRCOPY_USE_DMABUF_MMAP=1 GDRCOPY_ENABLE_LOGGING=1 GDRCOPY_LOG_LEVEL=2 \
  ./tests/gdrcopy_sanity -d 0 -t data_validation_v2_cumemalloc

GDRCOPY_USE_DMABUF_MMAP=1 ./tests/gdrcopy_copylat -d 0 -s 65536 -M default
```

`make exes` 依赖用户库，构建测试程序，无需编译加载 `gdrdrv.ko`。`make lib` 可单独构建用户库。`gdr_open()` 的日志应显示 `Using dma-buf backend`，同一属性查询应返回 `1`。CUDA 驱动至少报告 13.3，进程能动态加载真实的 `libcuda.so`，目标 GPU 还需支持 DMA-BUF CPU 映射。 [构建目标][build] · [动态加载][cuda-loader] · [后端选择][selection] · [运行属性][attributes]

## 如何准备显存

| 两类 CUDA 分配方式 | 初始化及分配路径 | 释放顺序与使用条件 |
| --- | --- | --- |
| 普通设备显存 | `cuInit()` → `cuDeviceGet()` → `cuDevicePrimaryCtxRetain()` → `cuCtxSetCurrent()` → `cuMemAlloc()`。测试用 `cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS)` 给整个 CUDA 分配设置同步内存操作属性 | 额外申请对齐余量，保存原分配地址用于 `cuMemFree()`。普通设备显存是两个后端的主要入门路径 |
| CUDA 虚拟内存管理 | 测试先查询 `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED`，设置 `allocFlags.gpuDirectRDMACapable = 1`，用 `cuMemGetAllocationGranularity()` 算粒度，再调用 `cuMemAddressReserve()` → `cuMemCreate()` → `cuMemMap()` → `cuMemSetAccess()` | GDRCopy 解映射并解除固定后，依次 `cuMemUnmap()`、`cuMemRelease()`、`cuMemAddressFree()`。CUDA 导出还要求虚拟地址区间有完整底层映射，分配位置及属性满足文档条件 |

[普通显存分配][alloc-regular] · [虚拟内存分配与释放][alloc-vmm] · [CUDA 导出对分配的要求][cuda-mem]

建议使用单个分配中对齐的范围。字符设备后端以 64 KiB GPU 页为固定粒度，DMA-BUF 导出以主机页粒度对齐。对于常见的 4 KiB 或 64 KiB 主机页，可以给普通分配多留 `GPU_PAGE_SIZE - 1` 字节，从中选择按 64 KiB 对齐的起点，确保所需的对齐范围仍由同一个 CUDA 分配覆盖。避免直接以 CUDA 统一管理内存，或以两个碰巧相邻的分配作为一个固定范围。 [GPU 页定义与公开限制][gdrcopy-limits] · [测试分配方式][alloc-regular] · [DMA-BUF 对齐实现][dmabuf-align]

## 同一份程序验证两种读写方向

下面的示例默认使用第一个可见 GPU。它在对齐后的 64 KiB 范围里访问偏移 128 字节处的数据。CPU 写入后通过 CUDA 读回校验，CUDA 再写入另一值并同步，CPU 从映射读回。应用可按日志验证选到的后端和映射类型。

```mermaid
flowchart TB
    A["cuMemAlloc 返回原始分配地址 allocation"]
    B["对齐后得到 device_ptr"]
    C["pin 加 map 得到 cpu_base"]
    D["目标 GPU 地址 device_ptr + 128"]
    E["目标 CPU 地址 cpu_base + 128"]
    F["同一段显存中的 4 字节"]
    A --> B --> C
    B --> D --> F
    C --> E --> F
```

**图 7　子区间访问。** 固定和映射的是整段对齐范围。应用在 CUDA 地址和 CPU 地址上分别增加同一个偏移，只复制实际需要的 4 字节。解除映射仍传 `cpu_base` 与原映射长度，释放 CUDA 显存仍传 `allocation`。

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

## 复制指令、映射属性和同步

### CPU 映射属性怎么用

| 属性 | CPU 侧含义 | 对应参数与适用条件 |
| --- | --- | --- |
| 写合并 `GDR_MAPPING_TYPE_WC` | CPU 可合并相邻写入，提高向设备窗口顺序写入的效率。经 PCI Express 读回的表现依赖平台，常比顺序写入差 | `gdr_map_v2(..., GDR_MAP_FLAG_REQ_WC_MAPPING)`，测试参数 `-M wc`。字符设备后端要求平台允许，DMA-BUF 要求导出的类型为 `WC` |
| 可缓存 `GDR_MAPPING_TYPE_CACHING` | CPU 可以通过缓存读写显存，使用具备一致性能力的平台及合适分配 | `GDR_MAP_FLAG_REQ_CACHE_MAPPING`，测试用 `-M cache`。默认是否选中取决于页和平台条件 |
| 设备内存 `GDR_MAPPING_TYPE_DEVICE` | 使用体系结构的设备内存属性，库走适配该属性的读写代码，处理访问宽度与对齐 | `GDR_MAP_FLAG_REQ_DEVICE_MAPPING`，测试用 `-M device`。该字符设备分支用于驱动标记为必须这样映射的平台 |
| 默认请求 | 由后端选择并报告实际属性 | `GDR_MAP_FLAG_DEFAULT`，测试用 `-M default`。用 `gdr_get_info_v2()` 查看最终的 `mapping_type` |

`gdrcopy_copylat -P -M default` 请求在固定时强制走 PCI Express 显存窗口，适用于支持该能力的平台。两条后端对 `GDR_PIN_FLAG_FORCE_PCIE` 的翻译分别是驱动控制标志和 CUDA 导出标志。属性 `GDR_ATTR_SUPPORT_PIN_FLAG_FORCE_PCIE` 可用来检查当前后端是否具备对应入口，具体设备和分配仍可能在 pin 时拒绝该请求。 [映射请求定义][public] · [内核属性限制][map-request] · [DMA-BUF 属性决定][dmabuf-align] · [测试参数][copylat-options]

### 从 copy 入口到 CPU 读写

```mermaid
flowchart TB
    A["用户拿到 CPU 映射地址"]
    B{"本次复制方向"}
    C["gdr_copy_to_mapping：主机缓冲区到显存"]
    D["gdr_copy_from_mapping：显存到主机缓冲区"]
    E["按映射属性、指令能力、对齐和长度选择 CPU 实现"]
    F["写合并路径：对齐头尾，批量读写中间块"]
    G["可缓存路径：memcpy"]
    H["设备内存路径：受约束的宽度访问"]
    I["按标志和映射属性执行写屏障"]
    J["按标志和映射属性在复制前执行读屏障"]
    A --> B
    B --> C --> E
    B --> D --> J --> E
    E --> F
    E --> G
    E --> H
    F --> I
    G --> I
    H --> I
```

**图 8　两个后端共用同一组 CPU 复制实现。** 读屏障在读取前执行，复制后可能还需要写屏障。例如部分读取实现使用非暂存写指令把读回数据写入主机缓冲区，写屏障也用于这个方向。 [读写入口与屏障接口][copy-entry] · [写实现][copy-write] · [读实现][copy-read]

- 写合并路径先处理头部对齐，再按可用且启用的 16、32、64 字节访问实现复制中间段，末尾处理剩余数据。x86 上有 SSE、AVX 系列和部分 CPU 支持的 `MOVDIR64B` 写实现。Arm64 有成对访问、NEON 和可用时的 64 字节访问。选择受编译支持、运行时探测、方向、标志和地址对齐影响。数据方向始终由调用方传入的 CPU 映射地址和主机地址决定。 [CPU 特性探测][cpu-probe] · [写与读分支][copy-write] · [读实现][copy-read]
- 默认复制标志启用相应的优化和写屏障，按映射类型决定是否执行专用写屏障，混合映射时可能执行完整屏障。`GDR_COPY_FLAG_READ_FENCE` 是显式读屏障标志，可通过 `gdr_copy_from_mapping_v2()` 请求。`gdr_copy_fence()` 也可在多次访问之间按标志执行 CPU 屏障。 [默认标志][copy-flags] · [屏障选择][copy-entry]
- 应用负责交接 GPU 与 CPU 的访问权。GPU 写完再交给 CPU 读取，可以先等待对应 CUDA 流完成。CPU 写完再提交要消费数据的 GPU 工作，应按映射类型保持正确的 CPU 写入顺序，再通过合适的 CUDA 工作提交或同步接口建立次序。复制函数没有 CUDA 流参数，已经在运行的 GPU 内核对数据完整性与顺序的观察，需要另外设计同步协议。 [公共头文件的同步约定][copy-flags] · [NVIDIA 内存排序说明][nvidia-sync]

## 测试程序与常见现象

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

[打开与选择][selection] · [字符设备校验][map-kernel] · [DMA-BUF 映射检查][map-dmabuf] · [上游方向说明][copy-direction] · [NUMA 测试][test-numa]

[build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/Makefile#L50-L88
[test-build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/Makefile#L1-L60
[driver-build]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/Makefile#L48-L82
[load]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/insmod.sh#L22-L54
[driver-modes]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L481-L505
[selection]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L112-L248
[cuda-loader]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/cuda_wrapper.c#L105-L165
[attributes]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1502-L1540
[alloc-regular]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/common.cpp#L85-L131
[alloc-vmm]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/common.cpp#L137-L326
[cuda-mem]: https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html
[gdrcopy-limits]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L480-L500
[dmabuf-align]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L284-L348
[map-dmabuf]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L637-L679
[map-request]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1271-L1337
[map-kernel]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrdrv/gdrdrv.c#L1586-L1671
[public]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L85-L164
[cpu-probe]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L904-L962
[copy-write]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1109-L1252
[copy-read]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1254-L1409
[copy-entry]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/src/gdrapi.c#L1411-L1475
[copy-flags]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/include/gdrapi.h#L169-L203
[nvidia-sync]: https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#sync-behavior
[test-data]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/sanity.cpp#L569-L795
[test-invalidation]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/sanity.cpp#L1026-L1125
[copylat-options]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/copylat.cpp#L71-L178
[test-lat]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/copylat.cpp#L283-L494
[test-bw]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/copybw.cpp#L69-L86
[test-api]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/apiperf.cpp#L132-L223
[test-pplat]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/tests/pplat.cu#L794-L920
[copy-direction]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L17-L35
[test-numa]: https://github.com/maxiaoxuxu/gdrcopy/blob/0d85ee38d696495592c1d589ab42e021d35cda61/README.md#L399-L475

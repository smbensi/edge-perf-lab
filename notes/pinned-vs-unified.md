# TL;DR

this file explores the different options to allocate memory on the host (CPU) or the device (GPU) and the pros and cons of each options.
We can see that pinned memory transfers faster than pageable but can be overused as we can't swapped it out.
We also have seen options to allocate memory that both devices can access it and the things to take into account.
Finally, we analyze the diffrent memory architecture between a T4 and a jetson 

# pinned vs pageable

* When we want to copy data from the CPU's RAM (Host) to the GPU's DRAM (Device). we observe differences in performance  depending on the host memory is pinned or pageable. if the memory is pageable the CUDA driver needs to create a staged buffer first and then the driver copy the pageable memory into the buffer then the DMA (Direct Memory Access) can transfer the data to the Device memoy. in the case of pinned memory the DMA can directly transfer the data to the device memory

* In our D2H tests, we measured for a PCIe Gen3 x16 whose peak performance is supposed to be 15.75 GB/s in pageable memory p50:4.64 GB/s (~30% of peak performance) and in pinned memory p50:13.12 GB/s (~80% of peak performance).

*  We need to carefully use pinned memory because it can't be swapped out so if we overuse it we can fill the CPU RAM and can't use it anymore

# Unified memory


* We have different ways to allocate memory : `malloc`, `cudaMalloc` , `cudaMallocHost`, `cudaMallocManaged`

* `malloc` allocates pageable memory on the CPU.

* `cudaMalloc` allocates memory on the GPU.

* `cudaMallocHost` allocates pinned memory on the CPU. simplified version of `cudaHostAlloc`

* `cudaMallocManaged`: cudaMallocManaged(&p, size) allocates managed memory: one pointer, pages live wherever they were last used. it reserves a virtual address range available either on the CPU and the GPU. At this moment, no physical memory is allocated.
At first touch, the processor that wants to write receive the adress range in its memory, for example the CPU.
If the GPU's kernel wants to access those pages like p[i], we have a page fault and the MMU (the memory management unit of the GPU) shows a page fault. The CUDA driver then transfers the pages through the PCIe: page migration. update the page tables then continue the kernel running.
If you know where the pages will run, use `cudaMemPrefetchAsync(p, size, deviceId, stream)` before the kernel. The driver will migrate all the memory as a block, without page fault at a speed near the cudaMemcpy's speed. You can use `cudaMemAdvise` to give more information to the driver.
Once the page has been accessed by the GPU, all the page sits on the GPU and we need to avoid ping-pong GPU-CPU because of the transfer costs


* `cudaHostAlloc` : cudaHostAlloc(&p, size, cudaHostAllocDefault). allocate pinned memory in the CPU's RAM. we have different options for the thirds arguments.
    - `cudaHostAllocDefault`: simple pinned memory like cudaMallocHost, fast transfer unsing cudaMemcpy.
    - `cudaHostAllocMapped` : pinned memory visible also by the GPU, it;s the zero-copy. the kernel reads directly the data in the CPU's RAM
    - `cudaHostAllocPortable` : for multi-GPU systems
    - `cudaHostAllocWriteCombined`: faster CPU writes over PCIe, very slow CPU reads


| Allocator | Where it lives | Who can access | Copy needed to use on GPU? | Typical H2D bandwidth / cost |
|---|---|---|---|---|
| `malloc` | CPU RAM | CPU | Yes | 4.64 GB/s |
| `cudaMalloc` | GPU DRAM | GPU | No | n/a |
| `cudaMallocHost` | CPU RAM | CPU | Yes | 12.32 GB/s |
| `cudaMallocManaged` | CPU/GPU | CPU/\GPU | No, driver migrates on demand | slow first touch (page faults); near cudaMemcpy with prefetch then ~320 GB/s |
| `cudaHostAlloc` | CPU RAM | CPU and GPU | No | evry GPU read crosses PCI (~12GB/s) |

When to use that:
- On T4 , the memeroy of the CPU and GPU are separated so depending on the scenario we'll allocate the memory on the most 
- On Jetson, the memory is unfied so it's better to allocate memory that can be usable by both the CPU or the GPU (`cudaHostAlloc` with cudaHostAllocMapped or `cudaMallocManaged`)


# Jetson

* in Jetson we have unified memory that is the DRAM for the CPU and the GPU is the same.
To avoid the copy we have 2 options:
    - `cudaMallocManaged` as explained before. So the pointer can be usev by the GPU or the CPU 
    - `cudaHostAlloc` with the option `cudaHostAllocMapped` like this we have zero-copy and each device can access this memory
* We can use `cudaMemcpy` but it's a waste of resources because it'll just copy from one place in the DRAM to another



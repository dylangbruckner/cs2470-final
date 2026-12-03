# NCU Profile Summary

| Metric                                   |                Value |
|------------------------------------------|----------------------|
| Duration                                 |              1.57 ms |
| Thread Inst / Element                    |                 19.1 |
| DRAM Throughput                          |              42.33 % |
| Memory Throughput (SOL)                  |              79.07 % |
| SM Throughput                            |              50.52 % |
| L1/TEX Cache Throughput                  |              63.67 % |
| Achieved Occupancy                       |              33.87 % |
| Theoretical Occupancy                    |              33.33 % |
| Registers / Thread                       |  128 register/thread |
| Shared Mem / Block                       | 10.56 Kbyte/block (dynamic), 1.02 Kbyte/block (driver) |
| L1 Hit Rate                              |               6.67 % |
| L2 Hit Rate                              |              85.03 % |
| Mem Busy                                 |              79.07 % |
| Max Bandwidth                            |              75.25 % |
| Memory Throughput (abs)                  |       253.77 Gbyte/s |
| Spill Requests                           |                    0 |
| Local Loads (inst)                       |                    0 |
| Local Stores (inst)                      |                    0 |
| L2 -> L1 Read                            |             0.002 GB |
| DRAM Read                                |             0.245 GB |
| DRAM Write                               |             0.154 GB |
| DRAM Total                               |             0.399 GB |
| DRAM / Model Bytes                       | 1.48x (0.270 GB model) |
| Active Warps / Scheduler                 |            4.32 warp |
| Eligible Warps / Scheduler               |            0.73 warp |
| Grid Size                                |                16384 |
| Block Size                               |                  128 |
| # SMs                                    |                80 SM |
| Waves Per SM                             |                51.20 |

## Pipe Utilization (% of peak, elapsed)
- lsu: 43.61%
- alu: 28.26%
- xu: 26.73%
- fma: 24.70%
- cbu_pred_on_any: 4.48%

## Issue Slots / IPC
- Issue Slots Busy: 50.52%
- Executed Inst (% of peak): 50.50%
- IPC (active cycles): 1.996
- IPC (elapsed cycles): 2.020

## Instruction Mix
- other (int/cvt/pred/ctrl): 145,162,240 (45.4%)
- fp32_nonfused (add/mul/other): 72,613,888 (22.7%)
- fp32_fused (fma): 71,565,312 (22.4%)
- branch: 9,895,936 (3.1%)
- shared_ld: 7,995,392 (2.5%)
- shared_st: 6,422,528 (2.0%)
- global_ld: 5,767,168 (1.8%)
- global_st: 524,288 (0.2%)
- **total warp instructions: 319,946,752**

## Top Warp Stall Reasons
- long_scoreboard: 29.7%
- wait: 17.7%
- selected: 12.6%
- barrier: 12.4%
- short_scoreboard: 12.2%

## NCU Rule Warnings
- **SOLBottleneck** (SpeedOfLight): Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the L2 bottleneck.
- **SOLFPRoofline** (SpeedOfLight_RooflineChart): The ratio of peak float (FP32) to double (FP64) performance on this device is 64:1.
- **HighPipeUtilization** (ComputeWorkloadAnalysis): ALU is the highest-utilized pipeline (28.3%) based on elapsed cycles in the workload, taking into account the rates of its different instructions.
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global loads from L2 might not be optimal. (est. global speedup: 1.034%)
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global stores to L2 might not be optimal. (est. global speedup: 3.315%)
- **SharedMemoryConflicts** (MemoryWorkloadAnalysis_Tables): The memory access pattern for shared loads might not be optimal and causes on average a 5.4 - way bank conflict across all 7995392 shared load requests.This results in 18350080 bank conflicts,  which represent 42.64% of the overall 43030513 wavefronts for shared loads. (est. global speedup: 27.15%)
- **IssueSlotUtilization** (SchedulerStats): Every scheduler is capable of issuing one instruction per cycle, but for this workload each scheduler only issues an instruction every 2.0 cycles. (est. local speedup: 20.93%)
- **FPInstructions** (InstructionStats): This kernel executes 71565312 fused and 72613888 non-fused FP32 instructions. (est. global speedup: 6.46%)
- **TheoreticalOccupancy** (Occupancy): The 4.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the hardware maximum of 12. (est. global speedup: 20.93%)
- **UncoalescedSharedAccess** (SourceCounters): This kernel has uncoalesced shared accesses resulting in a total of 19398656 excessive wavefronts (30% of the total 65011712 wavefronts). (est. global speedup: 30.2%)

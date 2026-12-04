**SELECTED_CONFIG: cuda (no Triton autotuning)**
**KERNEL_REGS: unknown**

# NCU Profile Summary

| Metric                                   |                Value |
|------------------------------------------|----------------------|
| Duration                                 |             20.78 ms |
| Thread Inst / Element                    |                 16.1 |
| DRAM Throughput                          |               6.27 % |
| Memory Throughput (SOL)                  |              75.09 % |
| SM Throughput                            |              55.12 % |
| L1/TEX Cache Throughput                  |              75.24 % |
| Achieved Occupancy                       |              33.17 % |
| Theoretical Occupancy                    |              33.33 % |
| Registers / Thread                       |  128 register/thread |
| Shared Mem / Block                       | 10.56 Kbyte/block (dynamic), 1.02 Kbyte/block (driver) |
| L1 Hit Rate                              |               1.90 % |
| L2 Hit Rate                              |              98.81 % |
| Mem Busy                                 |              75.09 % |
| Max Bandwidth                            |              65.56 % |
| Memory Throughput (abs)                  |        18.78 Gbyte/s |
| Spill Requests                           |                    0 |
| Local Loads (inst)                       |                    0 |
| Local Stores (inst)                      |                    0 |
| L2 -> L1 Read                            |            17.370 GB |
| DRAM Read                                |             0.235 GB |
| DRAM Write                               |             0.155 GB |
| DRAM Total                               |             0.390 GB |
| DRAM / Model Bytes                       | 1.40x (0.278 GB model) |
| Active Warps / Scheduler                 |            3.98 warp |
| Eligible Warps / Scheduler               |            0.88 warp |
| Grid Size                                |                16384 |
| Block Size                               |                  128 |
| # SMs                                    |                58 SM |
| Waves Per SM                             |                70.62 |

## Pipe Utilization (% of peak, elapsed)
- lsu: 53.11%
- alu: 30.13%
- xu: 28.29%
- fma: 27.12%
- cbu_pred_on_any: 4.18%

## Issue Slots / IPC
- Issue Slots Busy: 55.12%
- Executed Inst (% of peak): 55.12%
- IPC (active cycles): 2.209
- IPC (elapsed cycles): 2.205

## Instruction Mix
- other (int/cvt/pred/ctrl): 969,080,832 (44.9%)
- fp32_nonfused (add/mul/other): 492,830,720 (22.8%)
- fp32_fused (fma): 491,782,144 (22.8%)
- shared_ld: 59,375,616 (2.7%)
- branch: 55,771,136 (2.6%)
- shared_st: 46,792,704 (2.2%)
- global_ld: 42,467,328 (2.0%)
- global_st: 2,359,296 (0.1%)
- **total warp instructions: 2,160,459,776**

## Top Warp Stall Reasons
- long_scoreboard: 22.4%
- wait: 18.5%
- short_scoreboard: 15.7%
- selected: 13.9%
- barrier: 11.6%

## NCU Rule Warnings
- **SOLBottleneck** (SpeedOfLight): Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the L1 bottleneck.
- **SOLFPRoofline** (SpeedOfLight_RooflineChart): The ratio of peak float (FP32) to double (FP64) performance on this device is 64:1.
- **HighPipeUtilization** (ComputeWorkloadAnalysis): ALU is the highest-utilized pipeline (30.1%) based on elapsed cycles in the workload, taking into account the rates of its different instructions.
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global loads from L1TEX might not be optimal. (est. global speedup: 1.015%)
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global stores to L1TEX might not be optimal. (est. global speedup: 18.77%)
- **SharedMemoryConflicts** (MemoryWorkloadAnalysis_Tables): The memory access pattern for shared loads might not be optimal and causes on average a 5.3 - way bank conflict across all 59375616 shared load requests.This results in 135790592 bank conflicts,  which represent 43.16% of the overall 314623451 wavefronts for shared loads. (est. global speedup: 32.47%)
- **IssueSlotUtilization** (SchedulerStats): Every scheduler is capable of issuing one instruction per cycle, but for this workload each scheduler only issues an instruction every 1.8 cycles. (est. local speedup: 24.91%)
- **FPInstructions** (InstructionStats): This kernel executes 491782144 fused and 492830720 non-fused FP32 instructions. (est. global speedup: 7.013%)
- **TheoreticalOccupancy** (Occupancy): The 4.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the hardware maximum of 12. (est. global speedup: 24.91%)
- **UncoalescedSharedAccess** (SourceCounters): This kernel has uncoalesced shared accesses resulting in a total of 136839168 excessive wavefronts (29% of the total 465043456 wavefronts). (est. global speedup: 29.37%)

## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.32 |
|                      | STG      |           0.00 |
| MUFU                 | MUFU     |           1.02 |
| FFMA/FMUL/FADD       | FFMA     |           3.23 |
|                      | FMUL     |           3.27 |
|                      | FADD     |           0.03 |
| SHFL                 | SHFL     |           0.75 |
| int/addr             | IMAD     |           0.51 |
|                      | IADD3    |           0.23 |
|                      | LEA      |           0.13 |
|                      | SHF      |           0.07 |
|                      | LOP3     |           0.01 |
| cmp/sel              | ISETP    |           0.97 |
|                      | FSETP    |           0.01 |
|                      | FSEL     |           0.25 |
| conversions          | I2F      |           0.01 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.01 |
| MOV/PRMT             | MOV      |           0.14 |
|                      | PRMT     |           2.02 |
| shared ld/st         | LDS      |           0.44 |
|                      | STS      |           0.26 |
| branch/ctrl          | BRA      |           0.06 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.13 |
|                      | BAR      |           0.13 |
|                      | BSSY     |           0.13 |
|                      | BSYNC    |           0.13 |
| special              | S2R      |           0.00 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        14.3** |

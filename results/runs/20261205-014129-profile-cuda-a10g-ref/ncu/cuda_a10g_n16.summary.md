**SELECTED_CONFIG: cuda (no Triton autotuning)**
**KERNEL_REGS: unknown**

# NCU Profile Summary

| Metric                                   |                Value |
|------------------------------------------|----------------------|
| Duration                                 |              1.71 ms |
| Thread Inst / Element                    |                 19.1 |
| DRAM Throughput                          |              41.27 % |
| Memory Throughput (SOL)                  |              69.10 % |
| SM Throughput                            |              45.33 % |
| L1/TEX Cache Throughput                  |              58.45 % |
| Achieved Occupancy                       |              33.61 % |
| Theoretical Occupancy                    |              33.33 % |
| Registers / Thread                       |  128 register/thread |
| Shared Mem / Block                       | 10.56 Kbyte/block (dynamic), 1.02 Kbyte/block (driver) |
| L1 Hit Rate                              |               4.00 % |
| L2 Hit Rate                              |              90.85 % |
| Mem Busy                                 |              69.10 % |
| Max Bandwidth                            |              66.16 % |
| Memory Throughput (abs)                  |       247.41 Gbyte/s |
| Spill Requests                           |                    0 |
| Local Loads (inst)                       |                    0 |
| Local Stores (inst)                      |                    0 |
| L2 -> L1 Read                            |             2.128 GB |
| DRAM Read                                |             0.269 GB |
| DRAM Write                               |             0.154 GB |
| DRAM Total                               |             0.422 GB |
| DRAM / Model Bytes                       | 1.57x (0.270 GB model) |
| Active Warps / Scheduler                 |            4.33 warp |
| Eligible Warps / Scheduler               |            0.75 warp |
| Grid Size                                |                16384 |
| Block Size                               |                  128 |
| # SMs                                    |                80 SM |
| Waves Per SM                             |                51.20 |

## Pipe Utilization (% of peak, elapsed)
- lsu: 39.13%
- alu: 25.36%
- xu: 23.98%
- fma: 22.16%
- cbu_pred_on_any: 4.01%

## Issue Slots / IPC
- Issue Slots Busy: 45.33%
- Executed Inst (% of peak): 45.31%
- IPC (active cycles): 1.833
- IPC (elapsed cycles): 1.812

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
- long_scoreboard: 34.7%
- wait: 16.1%
- barrier: 14.2%
- selected: 11.6%
- short_scoreboard: 10.4%

## NCU Rule Warnings
- **SOLBottleneck** (SpeedOfLight): Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the L2 bottleneck.
- **SOLFPRoofline** (SpeedOfLight_RooflineChart): The ratio of peak float (FP32) to double (FP64) performance on this device is 64:1.
- **HighPipeUtilization** (ComputeWorkloadAnalysis): ALU is the highest-utilized pipeline (25.4%) based on elapsed cycles in the workload, taking into account the rates of its different instructions.
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global loads from L2 might not be optimal. (est. global speedup: 0.9081%)
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global stores to L2 might not be optimal. (est. global speedup: 2.894%)
- **SharedMemoryConflicts** (MemoryWorkloadAnalysis_Tables): The memory access pattern for shared loads might not be optimal and causes on average a 5.4 - way bank conflict across all 7995392 shared load requests.This results in 18350080 bank conflicts,  which represent 42.64% of the overall 43032987 wavefronts for shared loads. (est. global speedup: 24.92%)
- **IssueSlotUtilization** (SchedulerStats): Every scheduler is capable of issuing one instruction per cycle, but for this workload each scheduler only issues an instruction every 2.0 cycles. (est. local speedup: 30.9%)
- **CPIStall** (WarpStateStats): On average, each warp of this workload spends 3.2 cycles being stalled waiting for a scoreboard dependency on a L1TEX (local, global, surface, texture) operation. (est. global speedup: 30.9%)
- **CPIStall** (WarpStateStats): Check the Warp Stall Sampling (All Samples) table for the top stall locations in your source based on sampling data.
- **FPInstructions** (InstructionStats): This kernel executes 71565312 fused and 72613888 non-fused FP32 instructions. (est. global speedup: 5.796%)
- **TheoreticalOccupancy** (Occupancy): The 4.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the hardware maximum of 12. (est. global speedup: 30.9%)
- **UncoalescedSharedAccess** (SourceCounters): This kernel has uncoalesced shared accesses resulting in a total of 19398656 excessive wavefronts (30% of the total 65011712 wavefronts). (est. global speedup: 29.51%)

## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.34 |
|                      | STG      |           0.02 |
| MUFU                 | MUFU     |           1.19 |
| FFMA/FMUL/FADD       | FFMA     |           3.83 |
|                      | FMUL     |           3.70 |
|                      | FADD     |           0.25 |
| SHFL                 | SHFL     |           0.75 |
| int/addr             | IMAD     |           0.59 |
|                      | IADD3    |           0.48 |
|                      | LEA      |           0.19 |
|                      | SHF      |           0.08 |
|                      | LOP3     |           0.08 |
| cmp/sel              | ISETP    |           1.12 |
|                      | FSETP    |           0.06 |
|                      | FSEL     |           0.25 |
| conversions          | I2F      |           0.07 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.06 |
| MOV/PRMT             | MOV      |           0.23 |
|                      | PRMT     |           2.19 |
| shared ld/st         | LDS      |           0.48 |
|                      | STS      |           0.29 |
| branch/ctrl          | BRA      |           0.06 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.14 |
|                      | BAR      |           0.15 |
|                      | BSSY     |           0.19 |
|                      | BSYNC    |           0.19 |
| special              | S2R      |           0.02 |
| other                | HFMA2    |           0.07 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        17.1** |

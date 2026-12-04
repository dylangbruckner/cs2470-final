**SELECTED_CONFIG: cuda (no Triton autotuning)**
**KERNEL_REGS: unknown**

# NCU Profile Summary

| Metric                                   |                Value |
|------------------------------------------|----------------------|
| Duration                                 |              3.11 ms |
| Thread Inst / Element                    |                 19.1 |
| DRAM Throughput                          |              38.54 % |
| Memory Throughput (SOL)                  |              69.97 % |
| SM Throughput                            |              54.76 % |
| L1/TEX Cache Throughput                  |              70.16 % |
| Achieved Occupancy                       |              32.95 % |
| Theoretical Occupancy                    |              33.33 % |
| Registers / Thread                       |  128 register/thread |
| Shared Mem / Block                       | 10.56 Kbyte/block (dynamic), 1.02 Kbyte/block (driver) |
| L1 Hit Rate                              |               2.14 % |
| L2 Hit Rate                              |              91.89 % |
| Mem Busy                                 |              69.97 % |
| Max Bandwidth                            |              59.19 % |
| Memory Throughput (abs)                  |       115.51 Gbyte/s |
| Spill Requests                           |                    0 |
| Local Loads (inst)                       |                    0 |
| Local Stores (inst)                      |                    0 |
| L2 -> L1 Read                            |             2.340 GB |
| DRAM Read                                |             0.225 GB |
| DRAM Write                               |             0.134 GB |
| DRAM Total                               |             0.359 GB |
| DRAM / Model Bytes                       | 1.33x (0.270 GB model) |
| Active Warps / Scheduler                 |            3.95 warp |
| Eligible Warps / Scheduler               |            0.86 warp |
| Grid Size                                |                16384 |
| Block Size                               |                  128 |
| # SMs                                    |                58 SM |
| Waves Per SM                             |                70.62 |

## Pipe Utilization (% of peak, elapsed)
- lsu: 47.27%
- alu: 30.63%
- xu: 28.97%
- fma: 26.77%
- cbu_pred_on_any: 4.86%

## Issue Slots / IPC
- Issue Slots Busy: 54.76%
- Executed Inst (% of peak): 54.73%
- IPC (active cycles): 2.195
- IPC (elapsed cycles): 2.189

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
- long_scoreboard: 23.4%
- wait: 19.4%
- short_scoreboard: 14.8%
- selected: 13.8%
- barrier: 10.9%

## NCU Rule Warnings
- **SOLBottleneck** (SpeedOfLight): Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the L1 bottleneck.
- **SOLFPRoofline** (SpeedOfLight_RooflineChart): The ratio of peak float (FP32) to double (FP64) performance on this device is 64:1.
- **HighPipeUtilization** (ComputeWorkloadAnalysis): ALU is the highest-utilized pipeline (30.6%) based on elapsed cycles in the workload, taking into account the rates of its different instructions.
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global loads from L1TEX might not be optimal. (est. global speedup: 0.9684%)
- **MemoryCacheAccessPattern** (MemoryWorkloadAnalysis_Tables): The memory access pattern for global stores to L1TEX might not be optimal. (est. global speedup: 3.087%)
- **SharedMemoryConflicts** (MemoryWorkloadAnalysis_Tables): The memory access pattern for shared loads might not be optimal and causes on average a 5.4 - way bank conflict across all 7995392 shared load requests.This results in 18350080 bank conflicts,  which represent 42.63% of the overall 43042004 wavefronts for shared loads. (est. global speedup: 29.91%)
- **IssueSlotUtilization** (SchedulerStats): Every scheduler is capable of issuing one instruction per cycle, but for this workload each scheduler only issues an instruction every 1.8 cycles. (est. local speedup: 30.03%)
- **FPInstructions** (InstructionStats): This kernel executes 71565312 fused and 72613888 non-fused FP32 instructions. (est. global speedup: 7.002%)
- **TheoreticalOccupancy** (Occupancy): The 4.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the hardware maximum of 12. (est. global speedup: 30.03%)
- **UncoalescedSharedAccess** (SourceCounters): This kernel has uncoalesced shared accesses resulting in a total of 19398656 excessive wavefronts (30% of the total 65011712 wavefronts). (est. global speedup: 29.76%)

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

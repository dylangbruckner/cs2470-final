# TAGS.md — Fixed tag vocabulary for experiments

Tags are assigned to experiments in `experiments.jsonl`. Add new tags only with a one-line definition.

| Tag | Definition |
|-----|-----------|
| tiling | How the problem is decomposed into tiles/blocks |
| block_d | Block size along the d_inner dimension |
| num_warps | Number of warps per block |
| num_stages | Software pipelining stages |
| chunk_L | Chunk size along the sequence length dimension |
| vectorize | Vector load/store width |
| layout | Memory layout changes (transpose, padding, swizzle) |
| precision | Numeric precision changes (mixed precision, accumulation) |
| fusion | Fusing additional operations into the kernel |
| dstate | Changes related to d_state handling |
| registers | Register usage optimization |
| smem | Shared memory usage optimization |
| pipelining | Overlapping compute with memory operations |
| recompute | Trading recomputation for reduced memory traffic |
| autotune | Triton autotuning configuration changes |
| launch_config | Grid/block launch configuration |
| other | Anything not covered above |

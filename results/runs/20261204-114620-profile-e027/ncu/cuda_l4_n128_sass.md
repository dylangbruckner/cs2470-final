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

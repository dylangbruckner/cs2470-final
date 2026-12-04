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

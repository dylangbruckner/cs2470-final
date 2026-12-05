## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.31 |
|                      | STG      |           0.02 |
| MUFU                 | MUFU     |           1.44 |
| FFMA/FMUL/FADD       | FFMA     |           7.19 |
|                      | FMUL     |           4.31 |
|                      | FADD     |           1.62 |
| SHFL                 | SHFL     |           1.88 |
| int/addr             | IMAD     |           0.06 |
|                      | IADD3    |           1.12 |
|                      | LEA      |           0.02 |
|                      | SHF      |           2.66 |
|                      | LOP3     |           0.21 |
| cmp/sel              | ISETP    |           0.27 |
|                      | FSETP    |           0.62 |
|                      | SEL      |           0.02 |
|                      | FSEL     |           1.97 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.06 |
|                      | I2FP     |           0.19 |
| MOV/PRMT             | MOV      |           0.14 |
|                      | PRMT     |           1.31 |
| shared ld/st         | LDS      |           0.11 |
|                      | STS      |           0.09 |
| branch/ctrl          | BRA      |           0.01 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.19 |
| special              | S2R      |           0.02 |
|                      | CS2R     |           0.01 |
| other                | UIADD3   |           0.03 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        25.9** |

## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.35 |
|                      | STG      |           0.03 |
| MUFU                 | MUFU     |           1.75 |
| FFMA/FMUL/FADD       | FFMA     |           7.75 |
|                      | FMUL     |           6.25 |
|                      | FADD     |           2.38 |
| SHFL                 | SHFL     |           1.88 |
| int/addr             | IMAD     |           0.05 |
|                      | IADD3    |           1.32 |
|                      | LEA      |           0.01 |
|                      | SHF      |           3.26 |
|                      | LOP3     |           0.25 |
| cmp/sel              | ISETP    |           0.38 |
|                      | FSETP    |           1.00 |
|                      | SEL      |           0.00 |
|                      | FSEL     |           2.06 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.12 |
|                      | I2FP     |           0.25 |
| MOV/PRMT             | MOV      |           0.17 |
|                      | PRMT     |           1.62 |
| shared ld/st         | LDS      |           0.19 |
|                      | STS      |           0.19 |
| branch/ctrl          | BRA      |           0.03 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.38 |
| special              | S2R      |           0.00 |
|                      | CS2R     |           0.00 |
| other                | UIADD3   |           0.06 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        31.8** |

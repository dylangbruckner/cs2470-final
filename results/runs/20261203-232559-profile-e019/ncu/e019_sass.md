## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.03 |
|                      | STG      |           0.01 |
| MUFU                 | MUFU     |           1.19 |
| FFMA/FMUL/FADD       | FFMA     |           5.75 |
|                      | FMUL     |           5.75 |
|                      | FADD     |           1.88 |
| SHFL                 | SHFL     |           2.50 |
| int/addr             | IMAD     |           0.31 |
|                      | IADD3    |           0.58 |
|                      | LEA      |           0.07 |
|                      | SHF      |           2.19 |
|                      | LOP3     |           0.07 |
| cmp/sel              | ISETP    |           0.75 |
|                      | FSETP    |           0.28 |
|                      | SEL      |           1.13 |
|                      | FSEL     |           4.09 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.03 |
|                      | I2FP     |           0.06 |
| MOV/PRMT             | MOV      |           0.22 |
|                      | PRMT     |           1.09 |
| shared ld/st         | LDS      |           0.16 |
|                      | STS      |           0.19 |
| branch/ctrl          | BRA      |           0.03 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.25 |
| special              | S2R      |           0.00 |
|                      | CS2R     |           0.55 |
|                      | P2R      |           0.03 |
| other                | USHF     |           0.02 |
| other                | UIADD3   |           0.02 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        29.2** |

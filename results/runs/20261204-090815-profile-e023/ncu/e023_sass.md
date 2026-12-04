## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.38 |
|                      | STG      |           0.00 |
| MUFU                 | MUFU     |           1.02 |
| FFMA/FMUL/FADD       | FFMA     |           5.34 |
|                      | FMUL     |           5.62 |
|                      | FADD     |           0.48 |
| SHFL                 | SHFL     |           1.94 |
| int/addr             | IMAD     |           0.00 |
|                      | IADD3    |           0.30 |
|                      | LEA      |           0.01 |
|                      | SHF      |           2.02 |
|                      | LOP3     |           0.02 |
| cmp/sel              | ISETP    |           0.02 |
|                      | FSETP    |           0.03 |
|                      | SEL      |           0.00 |
|                      | FSEL     |           1.26 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.00 |
|                      | I2FP     |           0.01 |
| MOV/PRMT             | MOV      |           0.06 |
|                      | PRMT     |           1.01 |
| shared ld/st         | LDS      |           0.01 |
|                      | STS      |           0.02 |
| branch/ctrl          | BRA      |           0.01 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.02 |
| special              | S2R      |           0.02 |
|                      | CS2R     |           0.00 |
|                      | P2R      |           0.00 |
| other                | UIMAD    |           0.16 |
| other                | UIADD3   |           0.06 |
| other                | USHF     |           0.03 |
| other                | ULEA     |           0.02 |
| other                | UISETP   |           0.02 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        19.9** |

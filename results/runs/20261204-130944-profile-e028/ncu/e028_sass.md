## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.34 |
|                      | STG      |           0.01 |
| MUFU                 | MUFU     |           1.19 |
| FFMA/FMUL/FADD       | FFMA     |           5.88 |
|                      | FMUL     |           5.29 |
|                      | FADD     |           1.25 |
| SHFL                 | SHFL     |           2.12 |
| int/addr             | IMAD     |           0.02 |
|                      | IADD3    |           0.49 |
|                      | LEA      |           0.02 |
|                      | SHF      |           2.20 |
|                      | LOP3     |           0.08 |
| cmp/sel              | ISETP    |           0.20 |
|                      | FSETP    |           0.27 |
|                      | SEL      |           0.00 |
|                      | FSEL     |           1.63 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.03 |
|                      | I2FP     |           0.06 |
| MOV/PRMT             | MOV      |           0.09 |
|                      | PRMT     |           1.09 |
| shared ld/st         | LDS      |           0.08 |
|                      | STS      |           0.09 |
| branch/ctrl          | BRA      |           0.01 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.12 |
| special              | S2R      |           0.00 |
|                      | CS2R     |           0.02 |
|                      | P2R      |           0.00 |
| other                | UIMAD    |           0.16 |
| other                | UIADD3   |           0.11 |
| other                | UISETP   |           0.04 |
| other                | ULEA     |           0.03 |
| other                | ULDC     |           0.03 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        23.0** |

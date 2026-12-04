## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.34 |
|                      | STG      |           0.01 |
| MUFU                 | MUFU     |           1.19 |
| FFMA/FMUL/FADD       | FFMA     |           5.88 |
|                      | FMUL     |           5.30 |
|                      | FADD     |           0.97 |
| SHFL                 | SHFL     |           1.97 |
| int/addr             | IMAD     |           0.00 |
|                      | IADD3    |           0.45 |
|                      | LEA      |           0.00 |
|                      | SHF      |           2.21 |
|                      | LOP3     |           0.07 |
| cmp/sel              | ISETP    |           0.11 |
|                      | FSETP    |           0.25 |
|                      | SEL      |           0.00 |
|                      | FSEL     |           1.45 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.03 |
|                      | I2FP     |           0.06 |
| MOV/PRMT             | MOV      |           0.07 |
|                      | PRMT     |           1.09 |
| shared ld/st         | LDS      |           0.02 |
|                      | STS      |           0.03 |
| branch/ctrl          | BRA      |           0.01 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.06 |
| special              | S2R      |           0.00 |
|                      | CS2R     |           0.03 |
|                      | P2R      |           0.00 |
| other                | UIMAD    |           0.16 |
| other                | UIADD3   |           0.11 |
| other                | UISETP   |           0.04 |
| other                | ULEA     |           0.03 |
| other                | ULDC     |           0.03 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        22.0** |

## SASS Opcode Breakdown (thread inst / element)

| Group                | Opcode   |           this |
|----------------------|----------|----------------|
| global ld/st         | LDG      |           0.03 |
|                      | STG      |           0.01 |
| MUFU                 | MUFU     |           1.19 |
| FFMA/FMUL/FADD       | FFMA     |           5.88 |
|                      | FMUL     |           6.19 |
|                      | FADD     |           1.25 |
| SHFL                 | SHFL     |           2.12 |
| int/addr             | IMAD     |           0.00 |
|                      | IADD3    |           0.62 |
|                      | LEA      |           0.00 |
|                      | SHF      |           2.21 |
|                      | LOP3     |           0.07 |
| cmp/sel              | ISETP    |           0.43 |
|                      | FSETP    |           0.27 |
|                      | SEL      |           1.08 |
|                      | FSEL     |           3.52 |
| conversions          | I2F      |           0.00 |
|                      | F2I      |           0.00 |
|                      | F2FP     |           0.03 |
|                      | I2FP     |           0.06 |
| MOV/PRMT             | MOV      |           0.23 |
|                      | PRMT     |           1.09 |
| shared ld/st         | LDS      |           0.08 |
|                      | STS      |           0.09 |
| branch/ctrl          | BRA      |           0.01 |
|                      | EXIT     |           0.00 |
|                      | NOP      |           0.00 |
|                      | BAR      |           0.12 |
| special              | S2R      |           0.00 |
|                      | CS2R     |           0.53 |
|                      | P2R      |           0.02 |
| other                | UIMAD    |           0.16 |
| other                | UIADD3   |           0.08 |
| other                | ULEA     |           0.04 |
| other                | ULDC     |           0.03 |
| other                | USHF     |           0.02 |
|----------------------|----------|----------------|
| **TOTAL**            |          | **        27.5** |

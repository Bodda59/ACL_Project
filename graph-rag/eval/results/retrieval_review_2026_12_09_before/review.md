# Retrieval review (before the out-of-scope fix)

- Out-of-scope probes refused: 14/26
- In-scope controls unchanged: 12/12
- PDF examples matching the CSV-checked numbers: 8/8
- Templates audited: 52, with problems: 0
- Templates with subgraph data: 13/52

## Failed probes

- OOS-01 `What is the capital of France?` expected out_of_scope, got answer / T_circuit_search
- OOS-02 `What is the capital of Italy?` expected out_of_scope, got answer / T_circuit_search
- OOS-03 `What is the capital of Spain?` expected out_of_scope, got answer / T_circuit_search
- OOS-04 `Who is the president of Brazil?` expected out_of_scope, got answer / T_circuit_search
- OOS-05 `What is the population of Germany?` expected out_of_scope, got answer / T_circuit_search
- OOS-06 `What is the population of France?` expected out_of_scope, got answer / T_circuit_search
- OOS-07 `What is the currency of Japan?` expected out_of_scope, got answer / T_circuit_search
- OOS-08 `What language do they speak in Brazil?` expected out_of_scope, got clarify
- OOS-09 `How tall is Max Verstappen?` expected out_of_scope, got clarify
- OOS-10 `How tall is Lewis Hamilton?` expected out_of_scope, got clarify
- OOS-11 `Who won the 2019 Champions League?` expected out_of_scope, got clarify
- OOS-12 `Who won the 2018 FIFA World Cup?` expected out_of_scope, got clarify

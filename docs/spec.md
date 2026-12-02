# Momenta — Especificação e instruções de desenvolvimento

## 1. Papel e abordagem

Atue como um **Senior Data Scientist e Senior Software Engineer**, com experiência em sistemas de Machine Learning, processamento de dados, NLP, sistemas distribuídos, arquitetura de software e desenvolvimento de aplicações Python.

Seu objetivo é projetar e desenvolver o **Momenta**, uma ferramenta que identifica os momentos mais relevantes de episódios de podcasts publicados no YouTube, utilizando sinais de comportamento e engajamento do público.

Não encare o projeto como um experimento descartável ou um conjunto de scripts independentes. Mesmo começando com um MVP, construa uma base de software organizada, extensível, testável e preparada para evoluir.

Siga estas diretrizes:

- Priorize arquitetura modular, baixo acoplamento e alta coesão.
- Cada etapa do pipeline deve poder ser executada, testada e validada isoladamente.
- Separe regras de negócio, infraestrutura, integrações externas e processamento de dados.
- Utilize interfaces e contratos claros entre módulos.
- Prefira soluções simples e robustas a abstrações desnecessárias.
- Evite duplicação de código e responsabilidades sobrepostas.
- Utilize tipagem estática, validações e tratamento consistente de erros.
- Implemente testes automatizados desde o início.
- Projete os componentes para que possam ser substituídos sem exigir mudanças em todo o sistema.
- Documente decisões arquiteturais e premissas técnicas relevantes.
- Não implemente funcionalidades apenas por antecipação: mantenha o MVP enxuto, mas com fundamentos sólidos.

Antes de implementar cada etapa, explique brevemente a abordagem técnica, as decisões arquiteturais e as limitações conhecidas. Não avance escondendo problemas ou assumindo que integrações externas funcionam sem validação.

## 2. Visão do produto

**Nome:** Momenta

**Objetivo:** identificar automaticamente os momentos mais interessantes de episódios de podcasts, utilizando sinais de interesse coletivo observados no comportamento dos espectadores.

A hipótese central é que o comportamento agregado do público pode ajudar a identificar trechos de maior relevância, mesmo quando não existe uma avaliação explícita do conteúdo.

O sistema deverá analisar episódios de um canal público do YouTube e produzir um ranking de momentos relevantes, com justificativas e evidências para cada resultado.

O Momenta não deve depender exclusivamente de uma única métrica. A proposta é combinar diferentes sinais independentes para obter uma avaliação mais confiável.

### Escopo do MVP

- Entrada por ID de um canal do YouTube.
- Busca dos episódios públicos do canal.
- Coleta e análise de comentários.
- Obtenção de transcrições e timestamps.
- Identificação de momentos relevantes por diferentes métodos.
- Combinação dos sinais em uma pontuação final.
- Geração de relatórios em HTML, JSON e CSV.
- Execução por linha de comando (CLI).

**Não implementar nesta primeira versão:**
- Interface gráfica ou aplicação web.
- Corte automático de vídeos.
- Publicação automática de clipes.
- Sistema de usuários e autenticação.
- Infraestrutura distribuída ou processamento em nuvem obrigatório.

O MVP deve funcionar localmente, com possibilidade de expansão futura.

## 3. Os quatro sinais de relevância

O Momenta deverá utilizar quatro critérios independentes.

Cada critério precisa ter seu próprio módulo de processamento, seus próprios testes e uma saída padronizada.

### 3.1. Timestamps explícitos nos comentários

Identificar comentários que mencionam momentos específicos do vídeo.

Exemplos:

- "Esse trecho aos 12:45 foi sensacional."
- "Voltei para assistir de novo em 01:23:15."
- "A partir de 35:20 a conversa fica muito boa."

Requisitos:

- Identificar timestamps nos formatos MM:SS e HH:MM:SS.
- Normalizar todos os timestamps para segundos.
- Identificar múltiplos timestamps no mesmo comentário.
- Agrupar timestamps próximos em uma mesma região temporal.
- Começar com uma janela configurável de agrupamento, por exemplo, 30 segundos.
- Considerar quantidade de comentários, curtidas, respostas e autores únicos.
- Evitar que muitos comentários de um mesmo autor distorçam o resultado.
- Identificar comentários inválidos ou timestamps fora da duração do vídeo.

O resultado deverá ser uma lista de regiões temporais candidatas, com métricas que permitam entender por que cada uma foi considerada relevante.

### 3.2. Clustering semântico dos comentários

Identificar grupos de comentários que discutem o mesmo assunto, mesmo quando não mencionam timestamps.

Exemplo:

- "Nunca tinha pensado nisso dessa forma."
- "A explicação sobre esse assunto foi excelente."
- "Esse ponto sobre inteligência artificial é muito interessante."
- "Gostei muito da discussão sobre o futuro do trabalho."

Esses comentários podem representar interesse coletivo por determinado tópico.

Abordagem sugerida:

1. Remover comentários irrelevantes, spam e duplicações.
2. Gerar embeddings semânticos.
3. Agrupar comentários semelhantes.
4. Identificar clusters com quantidade relevante de autores distintos.
5. Gerar uma representação textual do assunto discutido.
6. Comparar cada cluster com segmentos da transcrição do episódio.
7. Recuperar os trechos mais semanticamente relacionados.
8. Calcular uma confiança para cada associação.

Tecnologias a avaliar:

- `sentence-transformers`
- Modelos multilíngues de embeddings.
- `HDBSCAN` para clustering, ou alternativas adequadas.
- Similaridade por cosseno.
- LLM para validação pontual de associações ambíguas.

Não utilizar um LLM para analisar individualmente todos os comentários. Priorizar embeddings, estatísticas e algoritmos de recuperação. Utilizar LLM somente quando agregar valor.

Não forçar correspondências entre comentários e transcrições quando a similaridade for baixa. O sistema deve permitir resultados sem correspondência e registrar a confiança da associação.

### 3.3. Engajamento coletivo

Medir a intensidade do interesse do público em torno de determinado assunto ou momento.

Considerar:

- Quantidade de comentários relacionados.
- Quantidade de autores únicos.
- Curtidas nos comentários.
- Quantidade de respostas.
- Distribuição do engajamento entre diferentes usuários.

É importante diferenciar volume de engajamento de diversidade de participação. Um único usuário publicando muitos comentários não deve representar interesse coletivo equivalente ao de dezenas de pessoas diferentes.

A coleta de respostas deve ser considerada explicitamente. A resposta inicial da API do YouTube pode não conter todas as respostas de uma conversa, portanto implemente a paginação e a obtenção de respostas adicionais quando necessário.

### 3.4. YouTube Most Replayed

Investigar a possibilidade de obter os dados utilizados pelo indicador visual de trechos mais reproduzidos do YouTube.

Esse sinal é particularmente interessante porque representa um comportamento diferente dos comentários: a repetição de determinados trechos pelos espectadores.

Entretanto, existe uma limitação técnica importante: os dados de Most Replayed não são disponibilizados diretamente pela API pública oficial do YouTube Data API v3.

Portanto:

- Investigue a possibilidade de obter essa informação por meio dos dados públicos disponibilizados pelo player ou pela página do vídeo.
- Avalie ferramentas como `yt-dlp`, mas não assuma que elas disponibilizam essa informação.
- Investigue estruturas de dados do player, payloads e representações da informação de popularidade.
- Faça um experimento técnico isolado antes de decidir pela implementação.
- Documente a confiabilidade, limitações e dependência de mecanismos não oficiais.
- Respeite os termos de uso e as restrições de acesso do YouTube.
- Não tente contornar DRM, autenticação, controles de acesso ou outras restrições.

Se for tecnicamente inviável ou instável, mantenha esse critério desabilitado e permita sua implementação futura.

O módulo deve ser independente dos demais, para que uma mudança na forma de obtenção dos dados não afete o restante do pipeline.

A intensidade do Most Replayed deve ser tratada como um sinal relativo de popularidade ao longo do vídeo, não como uma contagem absoluta de espectadores.

## 4. Transcrição e alinhamento temporal

O Momenta precisa relacionar os comentários com os trechos efetivamente falados no episódio.

Avalie:

- Transcrições públicas que estejam legitimamente disponíveis.
- Arquivos de áudio fornecidos pelo usuário.
- Fontes de áudio acessíveis e permitidas para processamento.

Não presuma que a API oficial de legendas do YouTube permite baixar livremente transcrições de vídeos de terceiros.

Para transcrição local, utilizar como primeira opção:

- `faster-whisper`
- Modelo `large-v3`, sujeito à avaliação de desempenho.
- GPU NVIDIA quando disponível.
- Timestamps por segmento.

A implementação deve permitir trocar o mecanismo de transcrição sem modificar os módulos de análise.

Defina uma interface de transcrição que receba uma fonte de áudio e retorne segmentos padronizados contendo:

- `start`
- `end`
- `text`

Preserve a granularidade temporal. Não transforme toda a transcrição em um único texto, pois o alinhamento dos comentários depende dos timestamps.

O pipeline deve conseguir continuar mesmo quando a transcrição de determinado episódio não estiver disponível, registrando quais análises ficaram comprometidas.

## 5. Modelo de pontuação

Cada critério deverá produzir uma pontuação independente, normalizada para uma escala comum.

Como hipótese inicial, utilizar:

| Critério | Peso inicial |
|---|---:|
| Timestamps explícitos | 35% |
| Clustering semântico | 25% |
| Engajamento coletivo | 20% |
| Most Replayed | 20% |

Esses pesos são parâmetros iniciais, não verdades estatísticas.

Requisitos:

- Todos os pesos devem ser configuráveis.
- Documentar como cada pontuação é calculada.
- Evitar que métricas com escalas diferentes dominem a pontuação final.
- Normalizar os resultados de maneira consistente.
- Tratar outliers e distribuições muito assimétricas.
- Permitir recalibração dos pesos com base em avaliações manuais.

**Tratamento de dados ausentes:** quando um critério não estiver disponível, não atribuir automaticamente pontuação zero. Recalcular a contribuição dos critérios disponíveis, respeitando os pesos relativos e registrando quais sinais participaram do resultado.

O sistema deverá manter a pontuação individual de cada critério, além da pontuação final.

## 6. Consolidação dos momentos

Um mesmo trecho pode ser identificado por diferentes critérios.

Por exemplo, um momento pode ter:

- Muitos comentários com timestamps.
- Um cluster semântico relevante.
- Alto engajamento.
- Um pico de Most Replayed.

Esses sinais devem reforçar a avaliação do mesmo momento, e não gerar quatro resultados duplicados.

Implemente uma etapa específica de consolidação temporal.

Requisitos:

- Agrupar regiões sobrepostas ou próximas.
- Considerar a duração e a continuidade dos segmentos da transcrição.
- Evitar dividir artificialmente uma mesma discussão.
- Evitar unir assuntos diferentes apenas porque estão próximos.
- Calcular um intervalo final de início e fim.
- Preservar a origem e as evidências de cada sinal.
- Permitir que os parâmetros de consolidação sejam configurados.

O resultado deve representar momentos compreensíveis e contextualizados, não apenas picos isolados de segundos.

## 7. Arquitetura de software

A arquitetura deve priorizar separação de responsabilidades e independência entre componentes.

Utilize uma arquitetura modular, inspirada em princípios de Clean Architecture e Ports and Adapters quando fizer sentido, sem criar complexidade desnecessária.

### Estrutura inicial sugerida

```text
momenta/
├── pyproject.toml
├── README.md
├── .env.example
├── .gitignore
├── configs/
│   └── default.yaml
├── docs/
│   ├── architecture.md
│   ├── decisions/
│   └── experiments/
├── src/
│   └── momenta/
│       ├── __init__.py
│       ├── main.py
│       ├── cli/
│       │   ├── commands.py
│       │   └── options.py
│       ├── core/
│       │   ├── models/
│       │   ├── interfaces/
│       │   ├── exceptions.py
│       │   └── scoring.py
│       ├── ingestion/
│       │   ├── youtube/
│       │   ├── comments/
│       │   └── metadata/
│       ├── transcription/
│       │   ├── service.py
│       │   └── providers/
│       ├── analysis/
│       │   ├── timestamps/
│       │   ├── semantic/
│       │   ├── engagement/
│       │   └── replay/
│       ├── matching/
│       ├── aggregation/
│       ├── reporting/
│       │   ├── html/
│       │   ├── json/
│       │   └── csv/
│       ├── storage/
│       │   ├── database.py
│       │   ├── repositories/
│       │   └── migrations/
│       └── infrastructure/
│           ├── logging.py
│           ├── settings.py
│           └── http.py
└── tests/
    ├── unit/
    ├── integration/
    ├── contract/
    ├── fixtures/
    └── e2e/
```

Essa estrutura é uma referência inicial. Ajuste quando houver justificativa técnica, mantendo a separação entre domínio, aplicação e infraestrutura.

### Responsabilidades

**core** — Contém entidades, modelos de domínio, contratos, interfaces e regras fundamentais. Não deve depender de APIs externas, banco de dados ou frameworks.

**ingestion** — Responsável por obter dados do YouTube e normalizá-los para os modelos internos.

**transcription** — Responsável pela obtenção e processamento de transcrições e segmentos temporais.

**analysis** — Contém os quatro métodos independentes de análise.

**matching** — Relaciona clusters semânticos e outras evidências com os segmentos da transcrição.

**aggregation** — Consolida os resultados dos diferentes critérios, calcula as pontuações finais e identifica os momentos.

**storage** — Responsável por persistência, cache, repositórios e migrações.

**reporting** — Transforma os resultados do domínio em relatórios legíveis e exportáveis.

**infrastructure** — Contém configurações, logging, clientes HTTP e implementações técnicas compartilhadas.

## 8. Contratos e modelos de dados

Defina modelos tipados e padronizados para a comunicação entre os módulos.

Utilize `Pydantic` para validação de dados e modelos de entrada/saída quando adequado.

Crie entidades para representar pelo menos:

- Channel
- Video
- Comment
- CommentReply
- Transcript
- TranscriptSegment
- TimestampEvidence
- SemanticCluster
- EngagementEvidence
- ReplayEvidence
- CandidateMoment
- FinalMoment
- AnalysisResult

Cada módulo de análise deve receber dados padronizados e retornar resultados padronizados.

Por exemplo, os quatro analisadores devem produzir evidências que possam ser consumidas pelo módulo de agregação sem que ele precise conhecer detalhes internos de implementação.

Inclua metadados como:

- Identificador do vídeo.
- Critério de origem.
- Timestamp inicial e final.
- Pontuação.
- Confiança.
- Quantidade de evidências.
- Justificativa.
- Versão do algoritmo utilizado.

Não permita que módulos compartilhem estruturas internas mutáveis sem contratos claros.

## 9. Testabilidade e qualidade

A testabilidade é um requisito central do projeto, não uma etapa posterior.

Cada módulo deve ser executável e testável isoladamente.

Implemente:

**Testes unitários**
- Parser de timestamps.
- Agrupamento temporal.
- Normalização de pontuações.
- Clustering semântico.
- Cálculo de engajamento.
- Matching entre clusters e transcrição.
- Consolidação de momentos.

**Testes de integração**
- Comunicação com a API do YouTube.
- Persistência e recuperação de dados.
- Integração entre transcrição e análise.
- Integração entre os analisadores e agregação.

**Testes de contrato**
- Validar os formatos de entrada e saída dos módulos.
- Garantir que implementações diferentes de uma mesma interface respeitem o contrato.

**Testes end-to-end**
- Executar o pipeline completo em um conjunto pequeno de dados controlados.

Boas práticas:

- Utilize `pytest`.
- Utilize fixtures realistas e dados sintéticos quando apropriado.
- Mocke serviços externos nos testes unitários.
- Não dependa da API do YouTube para executar a suíte de testes.
- Separe testes que necessitam de rede ou GPU dos testes rápidos.
- Teste casos extremos, dados ausentes, comentários duplicados, timestamps inválidos e vídeos sem comentários.
- Busque boa cobertura das regras de negócio, sem perseguir cobertura numérica artificial.

## 10. Persistência e reprocessamento

Utilize SQLite no MVP.

O armazenamento deve permitir:

- Cache de metadados de vídeos.
- Cache de comentários e respostas.
- Persistência de transcrições.
- Armazenamento de evidências de cada critério.
- Resultados intermediários.
- Resultados finais.
- Registro de versões dos algoritmos.

O pipeline deve evitar refazer etapas caras quando os dados não mudaram.

Por exemplo:

- Se os comentários já foram coletados, não coletá-los novamente sem necessidade.
- Se a transcrição já existe, não transcrever novamente.
- Se apenas o peso de um critério mudou, não refazer a coleta ou a transcrição.
- Se um algoritmo mudou, permitir reprocessar somente as etapas afetadas.

Implemente mecanismos de cache, identificação de versões e invalidação controlada.

Não misture a lógica de negócio diretamente com operações SQL.

Utilize repositórios ou interfaces de persistência para manter a independência do domínio em relação ao banco de dados.

## 11. Integração com YouTube

Utilize inicialmente o YouTube Data API v3.

O sistema deve conseguir:

1. Receber um Channel ID.
2. Encontrar os vídeos públicos do canal.
3. Obter metadados dos vídeos.
4. Coletar comentários.
5. Coletar respostas quando necessário.
6. Observar paginação e limites de quota.

Considere:

- Limites de quota da API.
- Erros temporários.
- Rate limiting.
- Vídeos sem comentários.
- Comentários desabilitados.
- Vídeos removidos ou privados.
- Falhas parciais durante a coleta.

Utilize retries com backoff exponencial para erros transitórios, respeitando os limites da API.

Não presuma que a API fornece todos os comentários existentes ou que a ordenação por relevância representa uma amostra completa e imparcial. Documente as limitações de coleta.

A coleta de dados deve ser independente da análise: os módulos de análise devem poder consumir dados previamente armazenados sem precisar acessar o YouTube.

## 12. Tecnologias sugeridas

Avalie as tecnologias abaixo e escolha versões compatíveis e estáveis.

| Responsabilidade | Tecnologia sugerida |
|---|---|
| Linguagem | Python 3.12+ |
| CLI | Typer |
| Validação e configurações | Pydantic / Pydantic Settings |
| HTTP | httpx |
| YouTube | YouTube Data API v3 |
| Banco | SQLite |
| ORM | SQLAlchemy |
| Migrações | Alembic |
| Transcrição | faster-whisper |
| Embeddings | sentence-transformers |
| Clustering | HDBSCAN |
| Similaridade | scikit-learn / FAISS, se necessário |
| Dados | Pandas ou Polars |
| Relatórios HTML | Jinja2 |
| Testes | Pytest |
| Qualidade | Ruff |
| Tipagem | Mypy ou Pyright |

Não adicione dependências sem necessidade. Prefira bibliotecas maduras e com manutenção ativa.

## 13. Interface CLI

O MVP não terá interface gráfica.

A execução principal deve seguir um padrão semelhante a:

```bash
momenta analyze \
  --channel-id UCXXXXXXXXXXXX \
  --limit 5
```

Opções esperadas:

```bash
momenta analyze --channel-id UCXXXXXXXXXXXX --limit 5
momenta analyze --channel-id UCXXXXXXXXXXXX --force
momenta analyze --channel-id UCXXXXXXXXXXXX --skip-transcription
momenta analyze --channel-id UCXXXXXXXXXXXX --skip-heatmap
momenta analyze --channel-id UCXXXXXXXXXXXX --output html
momenta analyze --channel-id UCXXXXXXXXXXXX --verbose
```

Os comandos devem ser simples, documentados e consistentes.

Permita executar etapas individuais para facilitar desenvolvimento, debugging e validação:

```bash
momenta collect
momenta transcribe
momenta analyze-timestamps
momenta analyze-semantic
momenta analyze-engagement
momenta analyze-replay
momenta aggregate
momenta report
```

Os argumentos específicos podem ser ajustados conforme a arquitetura final.

## 14. Relatórios

Cada episódio deverá gerar um relatório com os momentos mais relevantes.

Para cada momento, apresentar:

- Posição no ranking.
- Título ou descrição resumida.
- Timestamp inicial.
- Timestamp final.
- Link direto para o momento no YouTube.
- Trecho correspondente da transcrição.
- Pontuação final.
- Pontuação individual de cada critério.
- Quantidade de comentários relacionados.
- Curtidas e respostas.
- Quantidade de autores únicos.
- Intensidade de Most Replayed, quando disponível.
- Confiança da associação semântica.
- Justificativa para a seleção.

Formatos:

- HTML, como relatório principal.
- JSON, para integração e processamento posterior.
- CSV, para exploração e análise.

O relatório deve permitir entender não apenas quais momentos foram selecionados, mas também por que foram selecionados.

## 15. Estratégia de desenvolvimento

Desenvolva o projeto em fases pequenas, com entregas verificáveis.

### Fase 0 — Validação técnica

Antes de implementar o pipeline completo, valide os riscos técnicos:

1. Coleta de metadados de um canal público.
2. Coleta e paginação de comentários.
3. Obtenção de respostas.
4. Possibilidade de obtenção do Most Replayed.
5. Disponibilidade de transcrições ou fontes de áudio permitidas.
6. Execução do faster-whisper na GPU local.
7. Geração de embeddings multilíngues.
8. Clustering de comentários.

Cada experimento deve ser isolado, documentado e reproduzível.

Não deixe que uma hipótese não validada se transforme em dependência arquitetural.

### Fase 1 — Fundação do projeto

- Criar estrutura de diretórios.
- Configurar dependências.
- Configurar CLI.
- Criar modelos e contratos.
- Configurar banco de dados.
- Implementar logging.
- Configurar testes e ferramentas de qualidade.
- Documentar arquitetura inicial.

### Fase 2 — Ingestão

- Implementar integração com YouTube.
- Coletar canais, vídeos e comentários.
- Tratar paginação e respostas.
- Persistir dados.
- Implementar cache.

### Fase 3 — Timestamps explícitos

- Implementar parser.
- Normalizar timestamps.
- Agrupar regiões.
- Calcular evidências.
- Criar testes unitários e integração.

### Fase 4 — Transcrição

- Implementar interface de transcrição.
- Integrar faster-whisper.
- Persistir segmentos.
- Validar alinhamento temporal.

### Fase 5 — Análise semântica

- Gerar embeddings.
- Agrupar comentários.
- Identificar tópicos.
- Relacionar clusters com segmentos.
- Calcular confiança.

### Fase 6 — Engajamento coletivo

- Calcular métricas.
- Normalizar indicadores.
- Evitar distorções por usuários repetidos.

### Fase 7 — Most Replayed

- Implementar somente se a Fase 0 comprovar viabilidade técnica.
- Manter integração isolada e opcional.

### Fase 8 — Agregação

- Normalizar resultados.
- Combinar critérios.
- Tratar critérios ausentes.
- Consolidar momentos sobrepostos.
- Gerar ranking final.

### Fase 9 — Relatórios

- Criar relatórios HTML, JSON e CSV.
- Incluir evidências e justificativas.
- Validar os resultados com episódios reais.

### Fase 10 — Calibração

Avaliar manualmente pelo menos cinco episódios.

Comparar os momentos identificados com uma avaliação humana e investigar:

- Falsos positivos.
- Falsos negativos.
- Momentos relevantes não identificados.
- Critérios que dominam excessivamente a pontuação.
- Problemas de alinhamento temporal.
- Efeito de diferentes pesos e parâmetros.

Ajustar os algoritmos com base nas evidências, não apenas em impressões subjetivas.

## 16. Observabilidade e resiliência

Mesmo no MVP, implemente:

- Logging estruturado.
- Identificação do vídeo e da etapa em cada log.
- Mensagens de erro úteis.
- Tratamento de falhas por episódio.
- Retentativas para falhas transitórias.
- Registro de duração de cada etapa.
- Contagem de registros processados.
- Registro de etapas concluídas e pendentes.

Uma falha na análise de um vídeo não deve interromper necessariamente o processamento dos demais.

O pipeline deve permitir retomar execuções incompletas sem perder o trabalho já realizado.

## 17. Segurança e configuração

- Não armazenar chaves de API diretamente no código.
- Utilizar variáveis de ambiente.
- Manter `.env.example` sem credenciais reais.
- Validar configurações na inicialização.
- Não registrar segredos nos logs.
- Separar configurações de desenvolvimento, testes e execução.
- Respeitar limites e termos das APIs utilizadas.

## 18. Critérios de sucesso do MVP

O MVP será considerado funcional quando conseguir:

1. Receber um Channel ID.
2. Identificar e coletar episódios públicos.
3. Coletar comentários e respostas disponíveis.
4. Identificar timestamps explícitos.
5. Processar comentários semanticamente.
6. Relacionar assuntos com trechos da transcrição.
7. Calcular métricas de engajamento.
8. Incorporar Most Replayed caso a viabilidade tenha sido comprovada.
9. Combinar os sinais disponíveis.
10. Consolidar momentos sem duplicações.
11. Gerar ranking e relatórios explicáveis.
12. Executar testes automatizados de cada etapa.
13. Reprocessar etapas sem repetir desnecessariamente o trabalho anterior.

## 19. Diretrizes de execução para o agente de desenvolvimento

Não tente implementar todo o projeto de uma vez.

Trabalhe de maneira incremental e colaborativa:

1. Comece avaliando os requisitos e propondo a arquitetura.
2. Identifique riscos e decisões que precisam ser validadas.
3. Apresente a estrutura inicial do projeto.
4. Implemente uma etapa por vez.
5. Crie testes junto com cada funcionalidade.
6. Execute os testes antes de avançar.
7. Documente as decisões relevantes.
8. Informe limitações e problemas encontrados.
9. Não simule integrações reais que ainda não foram testadas.
10. Não declare uma etapa concluída sem evidências de funcionamento.

Ao tomar decisões técnicas, explique brevemente as alternativas e justifique a escolha.

Sempre que possível, mantenha os módulos independentes e substituíveis por implementações alternativas.

**Princípio fundamental:** o Momenta deve ser construído como um produto de software modular e sustentável, não como um notebook ou script de análise que acumula funcionalidades. O objetivo é começar pequeno, validar hipóteses rapidamente e evoluir sem precisar reescrever a arquitetura a cada nova funcionalidade.

O resultado esperado é uma base sólida de Data Science e Engenharia de Software, com pipeline reproduzível, componentes testáveis, resultados explicáveis e capacidade de evolução.

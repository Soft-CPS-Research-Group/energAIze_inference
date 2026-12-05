# energAIze Inference

Serviço HTTP que executa um algoritmo para uma instalação. Recebe observações e previsões do Percepta, prepara as entradas esperadas pelo algoritmo e devolve uma decisão. No modo gerido, a resposta identifica a instalação e a versão em execução e explica as correções aplicadas aos valores propostos. Quem recebe a decisão é responsável por a guardar ou a encaminhar para o equipamento.

### Policies trained in Algorithms

Run `algorithms-inference BUNDLE NEW_DIRECTORY --building BUILDING --site-id SITE` in the producer environment, or configure `bundle.inference_site` in the training job. The delivery seals its files and checks reference actions. Output conversions declare the physical units and separate positive and negative scale factors. Choose the consumer path by the delivered manifest:

| Delivery | Inference path |
| --- | --- |
| ONNX, `rule_based` or vector `algorithms_bundle` | Use candidate preparation with the manifest hash and the installation's input and actuator bindings. Managed activation requires v2 configuration with `channels-1`. A sealed vector delivery can also be evaluated through the policy API. |
| `algorithms.typed_site.v1` or `algorithms.entity_site.v1` | Use `/admin/v1/policy/evaluations`, its step-by-step session, or the selected-observation path when the inputs are supported. |
| `algorithms.recorded_decisions.v1` | Use the explicit policy replay API with the site's recorded intervals. |

See the [producer's delivery guide](https://github.com/Soft-CPS-Research-Group/Algorithms/blob/main/docs/inference_bundle.md#deliver-a-policy-to-one-site) for format-specific export arguments.

The CPU, CUDA server and JetPack 5 release Dockerfiles install the Algorithms interpreter at `/opt/algorithms/bin/python`. Set the Actions variable `ALGORITHMS_RUNTIME_DIGEST` to the multi-architecture digest from the official Algorithms `runtime-distribution` job. While that variable is unset, pushes to `main` run the inference tests and leave image publication pending. Once configured, the next successful push can publish the server image. JetPack 5 uses the ARM64 CPU wheel for Algorithms workers and TensorRT for supported ONNX graphs. The CUDA server image includes PyTorch for CUDA 12.4.

To build from that release locally:

```sh
export ALGORITHMS_RUNTIME_IMAGE="calof/opeva_simulator@${ALGORITHMS_RUNTIME_DIGEST:?}"
docker build --build-arg ALGORITHMS_RUNTIME_IMAGE -f Dockerfile.cpu -t energaize-inference:cpu .
```

With a local Algorithms checkout, build its wheel, stage it with `docker/runtime/package.sh`, and pass the staging directory as `--build-context algorithms_release=/absolute/path/to/stage` in place of the image argument. The same context works with the Training API Dockerfile.

For an active vector `algorithms_bundle` worker, bind `episode_step` to the physical decision sequence and deliver every interval in order. A managed activation journals each worker interval and its proposal. On restart or worker failure it verifies the saved decisions once in order before continuing. For an activation created before journalling was available, supply the missing historical intervals from the exported start once. The default startup and response timeout is 60 seconds, configurable via `ALGORITHMS_RUNTIME_TIMEOUT_SECONDS`. Preparation and activation leave installation permissions, safety checks and equipment routing in control of the site.


### Avaliar um bundle de qualquer comparador

Envie `bundle.directory`, `manifest_sha256` e `frames` a `POST /admin/v1/policy/evaluations` com autenticação administrativa. O manifesto seleciona o backend. Os modelos ONNX e as regras vetoriais recebem `features`; os comparadores por equipamento recebem `observations` e `entity_frame`. O GNN-DT precisa da medição da potência aplicada aos carregadores e do resultado do intervalo anterior. O MPC usa as previsões disponíveis nessa decisão. Para o oráculo histórico bastam `site_id` e o intervalo absoluto em `sequence`.

Para repetir o ensaio passo a passo, use `POST /admin/v1/policy/sessions/{uuid}/steps` com `frame` no singular e uma sequência consecutiva. A sessão recupera o histórico após reinício e identifica repetições da mesma decisão. Cada pedido de sessão admite um frame de até 8 MiB. O limite de 128 frames aplica-se às avaliações em lote. Estas rotas devolvem propostas em modo de observação.

Para acompanhar a política selecionada na instalação, envie `{choice, frame}` a `POST /admin/v1/observation-policy/sessions/{uuid}/steps`. Conserve o UUID em todo o episódio. O motor processa um novo intervalo por pedido. Uma repetição idêntica recupera o recibo guardado. O worker compatível de TI-MARL V2 guarda um ponto de recuperação a cada oito intervalos, na mesma transação da decisão. Após reiniciar, a Inference recupera o estado causal e verifica até oito decisões gravadas antes de avançar. Sessões antigas ou sem um ponto de recuperação válido podem ser reconstruídas pelo diário completo. Os restantes backends conservam o seu mecanismo de recuperação. A sequência pode ultrapassar 128 intervalos e cada frame admite até 8 MiB. O recibo inclui unidades e `dispatched: false`. Uma nova seleção requer uma nova sessão.

**Observar a Inference no servidor.** Com uma instalação declarada e um bundle selecionado, a rota `POST /inference/sites/{site_id}/models/{model_id}/observe` recebe cada intervalo do Percepta e devolve `observation.commands` com `dispatched: false`. O pedido usa o token de ciclos e o cabeçalho `X-Installation-Context`. O manifesto determina a cadência. Para ensaiar uma casa simulada, o script seguinte cria uma instância temporária da Inference em loopback, seleciona o bundle e verifica as propostas contra o Algorithms. Este percurso funciona independentemente do serviço Fail-safe.

```sh
python scripts/smoke_selected_observation.py bundle/ instalacao.json ciclos.jsonl.gz --restart-after 672
```

Execute a partir do checkout, num ambiente com as dependências do backend selecionado. Cada linha contém `{"message": ..., "commands": [...]}` com a mensagem Percepta e as propostas de referência desse intervalo. O exemplo usa 673 linhas ou mais. Depois da linha 672, o script reinicia a API, verifica o recibo repetido e mede o primeiro intervalo novo. Os tempos são de pedidos HTTP locais com reprodução acelerada.

## Escolher o modo de execução

| Preciso de… | Modo | Onde começar |
| --- | --- | --- |
| Preparar um bundle, testar uma proposta, trocar de algoritmo e recuperar a versão após reinício | Gerido: contexto da casa, configuração e ativação explícitos; pedidos em `/inference/v2` | [Operar uma instalação](docs/operacao.md) |
| Executar um bundle existente pela interface `/admin/load` e `/inference`, incluindo estratégias especializadas iCharging/RH1 | Clássico: carregamento por manifesto e seleção de agente por pedido | [Referência da API clássica](docs/api_contract.md) |

Um **bundle** contém o manifesto, o modelo ONNX ou política JSON e os ficheiros referenciados. O **contexto da instalação** descreve os equipamentos, canais, unidades e limites daquela casa. O **pedido de inferência** traz os valores de um ciclo. São três entradas distintas: acrescentar uma chave à mensagem não instala um carregador nem muda o algoritmo. O Runtime deve comunicar a alteração de composição. O serviço não descobre equipamentos, não treina modelos e não faz deployments.

## Executar no portátil

Num checkout novo, criar o ambiente na raiz do repositório com Python 3.10, a versão usada pela integração contínua. Se o ambiente já estiver instalado, basta executar a última linha:

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Sem configuração nem manifesto de arranque, o processo responde em [health](http://127.0.0.1:8000/health) e aguarda um modelo. A [API interativa](http://127.0.0.1:8000/docs) mostra os corpos aceites. Para experimentar o modo gerido desde o arranque, seguir o guia em vez de iniciar uma segunda instância na mesma porta.

Para Docker, [compose.preparation.yml](compose.preparation.yml) descreve o modo gerido com uma pasta de bundles só de leitura e outra de estado persistente. O [Compose clássico](docker-compose.yml) usa os bundles de exemplo, publica a porta configurada e monta uma pasta de logs. O [perfil GPU](docker-compose.gpu.yml) requer um runtime NVIDIA compatível. Estes ficheiros descrevem como lançar o serviço; não identificam o que está instalado numa casa.

## Imagens e releases

As releases CPU usam a tag `calof/energaize_inference:vX.Y.Z` e um único
manifesto para `linux/amd64` e `linux/arm64`. No servidor, selecionar
`CPUExecutionProvider` e o runtime Docker `runc`. A partir da série 0.3,
a imagem inclui o interpretador do Algorithms identificado pelo digest da release.
A imagem usa as mesmas rotas e contratos nas duas arquiteturas. A compatibilidade
do host e os recursos de uma instalação continuam a exigir ensaio no destino.

O `Dockerfile` e as tags `latest`/`pilot-<commit>` mantêm o perfil CUDA da cloud.
O `Dockerfile.cpu` usa ONNX Runtime CPU e as restantes dependências partilhadas.
Para reproduzir a instalação CPU fora de Docker, usar `requirements-cpu.txt`.

Uma tag Git `vX.Y.Z` cujo commit pertença a `main` inicia o workflow
`CPU multi-architecture release`. A CI testa o candidato por digest em runners
AMD64 e ARM64 nativos. Em cada arquitetura, ativa um modelo ONNX, envia uma
mensagem de ensaio no formato do Percepta e verifica a decisão, a correção de
safety e a recuperação após reinício. Também exporta a política de referência
do commit oficial do Algorithms e compara as propostas do worker CPU através
da API de avaliação da Inference. A CI publica a tag versionada após os dois
testes passarem em ambas as arquiteturas.
Este workflow não faz deployment nem acede às casas.

## GPU na Jetson Xavier

A release CPU `v0.2.0` não utiliza a GPU. Na Xavier da Régua (L4T 35.3.1,
CUDA 11.4, TensorRT 8.5.2.2), em 22/11/2026, três ONNX sintéticos foram comparados nativamente:
CPU na imagem publicada, com dois threads; GPU no TensorRT instalado, sem
fallback CPU. Cem ciclos após aquecimento, batch 1, transferências GPU incluídas;
sem HTTP/rede, sem alterar clocks ou modo de energia.

| Rede (larguras) | CPU mediana | GPU FP32 | GPU com FP16 permitido |
| --- | --- | --- | --- |
| 64–32–2 | 0,049 ms | 0,325 ms | 0,322 ms |
| 64–1024–1024–1024–2 | 0,428 ms | 0,473 ms | 0,563 ms |
| 64–2048–2048–2048–2 | 1,253 ms | 1,183 ms | 0,734 ms |

O erro absoluto máximo foi 2,99e-7 em FP32 e 0,00108 com FP16 permitido,
nos oito vetores de referência. A construção FP16 avisou sobre pesos subnormais:
este ensaio não certifica a precisão de um algoritmo real. A rede maior ganhou
aproximadamente 1,7×; as pequenas não justificaram a GPU. É uma comparação
exploratória de dois motores e precisões, não uma garantia de desempenho geral.

O [Dockerfile.jetson](Dockerfile.jetson) integra agora o serviço com TensorRT
8.5.2.2/Python 3.10 e mantém ONNX Runtime CPU. O bundle escolhe
`config.execution_device: "cpu"` ou `"gpu"`; a resposta identifica o motor.
Ver [configuração, limites e troca](docs/operacao.md#cpu-e-gpu-na-mesma-jetson)
e [Compose Jetson](compose.jetson.yml). Não selecionar a imagem CUDA AMD64 da
cloud para a Xavier.

Na Jetson real passou o ensaio HTTP GPU → CPU → GPU, com 16 pedidos simultâneos
variados, recuperação após reinício e safety: entrada 3000 W, propostas 6 + 6 kW,
saída corrigida 6 + 2 kW. O cliente AsyncHTTP e o serviço de inferência do Percepta
na imagem `clar1ssesousa/data-provider@sha256:77e0d36b2ba5dc6ac9405822a93747c155603f7e01012786ab19a05323153b5b`
também enviaram o ciclo e receberam a decisão GPU. O armazenamento desse ensaio
foi um destino em memória, sem MongoDB ou comandos físicos. Um segundo ensaio,
sem runtime NVIDIA, comprovou CPU funcional e recusa de um bundle GPU sem
alterar a versão ativa. Os modelos continuam sintéticos; validar precisão,
operadores e latência dos bundles reais antes de os colocar em serviço.

Em 01/12/2026, o mesmo modelo ONNX de ensaio do exportador Algorithms
(`41ea74d1a3f2`, lote simbólico) reproduziu as nove decisões de referência
em ONNX Runtime CPU e em TensorRT na Xavier. Ambos recuperaram cinco
intervalos após reinício. O ensaio correu com o código da Inference montado
num contentor temporário sobre a imagem JetPack 5 existente.

O workflow manual `Jetson JetPack 5 image` publica
`calof/energaize_inference:jetson-jp5-<commit>` após construção ARM64 e ensaio
HTTP CPU. A validação GPU é feita separadamente no equipamento real, nunca
inferida de uma construção CI sem GPU. A release CPU `v0.2.0` é preservada.

O ensaio reproduzível está em [benchmark_jetson_gpu.py](scripts/benchmark_jetson_gpu.py).
Gerar os ficheiros com `--prepare DIR`; executar `--cpu DIR` dentro da imagem
CPU na Jetson e `--gpu DIR` no ambiente TensorRT 8 (opcional `--fp16`).
A pasta deve ser temporária e removida depois. Os modelos, referências e
containers deste ensaio foram removidos; VPN, drivers, worker e piloto preservados.

## Alterar e verificar o código

O [guia para agentes](AGENTS.md) reúne os contratos a preservar, os pontos de entrada e os testes por percurso.

| Alteração | Começar em |
| --- | --- |
| Corpo dos pedidos e respostas | [Rotas HTTP](app/routers) e [contratos versionados](app/contracts) |
| Como uma mensagem passa a entradas do algoritmo | [Adaptação e execução](app/adapters/channel_message.py) |
| Como aceitar um bundle ou configuração | [Preparação](app/preparation) e [schemas publicados](contracts) |
| Regras físicas e auditoria | [Safety](app/adapters/safety_policy.py) |
| Troca de algoritmo, estado e recuperação | [Ciclo de vida](app/lifecycle) |
| Carregamento e execução clássicos | [Serviço de aplicação](app/application), [adaptadores](app/adapters) e [motores ONNX/RBC](app/services/runtimes) |

```sh
.venv/bin/python -m pytest -q
.venv/bin/python scripts/export_contract_schemas.py --check
.venv/bin/python scripts/export_preparation_schema.py --check
.venv/bin/python scripts/export_safety_schemas.py --check
```

Os [exemplos](examples) e os [pedidos Postman](postman) acompanham o código. O histórico das iterações e das suas verificações está nas [evidências da entrega](https://linear.app/softcps/document/inferencia-evidencias-das-iteracoes-1-6-e-integracao-pendente-236cd094e956).

### Replay TI-MARL V2 house telemetry

With managed preparation configured, POST to `/admin/v1/typed-policy/evaluations` with the admin bearer token, `bundle.directory` relative to the approved bundle root, its `manifest_sha256`, and 1–128 consecutive `frames` in chronological order. Each request starts fresh and returns proposals only. Keep the full sequence for reproducibility. The actor uses the pinned `ALGORITHMS_RUNTIME_PYTHON`. GPU deliveries need a CUDA-enabled PyTorch installation on the destination. The reservation solver runs on CPU.

Each frame carries `site_id`, `frame_id`, `sequence`, `topology_version` and `timestamp_seconds` on one physical clock. In `observations`, key each meter by its manifest binding and provide its `value` array, `unit`, reading time and optional quality. Supply typed `entities`, `health_evidence` and `execution_feedback` (empty arrays when appropriate). Entity owners use the trained building ID. Returned commands include the installation equipment ID, action, physical value, unit and decision timestamp. For a start command the value is boolean.

The `forecasts` object carries `issued_at_seconds`, `received_at_seconds`, `valid_from_seconds`, `interval_seconds` and a `channels` object keyed by the manifest's three forecast bindings. Supply null for an unavailable forecast. Later arrivals cannot inform earlier decisions. This route operates independently of activation and physical dispatch.

For single-step replay, send `bundle`, `manifest_sha256` and one `frame` to
`POST /admin/v1/typed-policy/sessions/{uuid}/steps`. Keep the session UUID and
the configuration store across restarts. Retrying the same interval returns its
stored receipt. Gaps, changed readings for a committed interval and bundle
changes require correction or a new session. Each new step advances the resident policy once. On restart the service loads its private bundle copy and verifies the committed prefix once. Each frame may contain up to 8 MiB.
Readings with a manifest `observation_sources` entry carry the corresponding
`source_entity_id`. These endpoints return proposals with `dispatched: false`.


O mesmo endpoint de avaliação aceita `algorithms.entity_site.v1` para comparadores
do Algorithms. A configuração da entrega indica os edifícios e os canais necessários.
Cada pedido leva as observações por nome e o estado das entidades no instante da
decisão, incluindo as previsões emitidas. O backend CPU devolve as propostas para o
equipamento associado à casa. Para consultar o oráculo, `algorithms.recorded_decisions.v1`
recebe o identificador da casa e o intervalo absoluto do ensaio. A API devolve as
ações registadas com `dispatched: false`.

À quota de sessões, uma nova seleção pode recuperar o espaço de uma seleção anterior ou de uma sessão Percepta de um contexto substituído. Para retirar uma sessão administrativa terminada, use `DELETE /admin/v1/observation-policy/sessions/{session}` para a política selecionada ou `DELETE /admin/v1/policy/sessions/{session}` para o replay explícito. A sessão Percepta da seleção e contexto atuais permanece reservada. O último replay de uma revisão liberta a cópia partilhada do bundle quando a sessão é retirada.

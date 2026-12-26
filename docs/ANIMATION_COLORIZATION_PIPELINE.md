# Estratégia de colorização em camadas — Steamboat Willie

## Decisão

A colorização não deve mais ser feita por uma única IA que tenta adivinhar a cor do quadro inteiro. O novo fluxo combina dois modelos especializados em animação com pintura humana em camadas e propagação temporal de cada elemento.

As quatro ferramentas têm funções diferentes e não são intercambiáveis:

1. **LVCD — primeira candidata de colorização temporal.** Modelo de difusão de vídeo guiado por line art e imagens de referência. Foi desenvolvido para consistência entre quadros e sequências mais longas por amostragem com sobreposição e referência anterior. Repositório: https://github.com/luckyhzt/LVCD
2. **AnimeColor — segunda candidata independente.** Modelo de colorização de animação guiado por referências, combinando informação semântica de cor e detalhes finos. Deve receber os mesmos quadros-chave e a mesma sequência de line art usada no teste LVCD. Repositório: https://github.com/IamCreateAI/AnimeColor
3. **TVPaint Animation Professional — pintura e correção controlada.** É a etapa de direção de arte: estabelecer paletas, separar personagens/objetos/cenário em camadas e corrigir quadros-chave. O TVPaint Professional oferece CTG Layers para colorização inteligente e gerenciamento de camadas. Site: https://tvpaint.com/en/products/professional
4. **EbSynth — propagação das pinturas.** Cada camada pintada em quadros-chave é propagada pela sequência original como uma trilha independente. Elementos que se movem separadamente devem ser trilhas distintas, com PNGs transparentes. Site: https://ebsynth.com/

O Toon Boom Harmony pode ser usado como alternativa de acabamento manual ao TVPaint, mas não é uma quinta etapa obrigatória.

## Ordem de trabalho

### 0. Preparação e seleção de cena
Usar os quadros sem perdas já extraídos do MP4 original. Escolher uma cena curta, sem atravessar cortes, com personagens, objetos e fundo visíveis. Preparar um pacote que contenha os quadros de origem, quadros-chave, uma camada inicial dos traços originais (line art), modelos RGBA transparentes para pintura e um manifesto de tempo.

O script tools/prepare_artist_package.py prepara esse material. Os modelos de camada vazios são apenas telas transparentes: não são máscaras semânticas e não fingem ter identificado automaticamente Mickey, Minnie ou os objetos.

### 1. Duas propostas de IA, em condições iguais
Executar LVCD e AnimeColor na mesma cena, com as mesmas imagens de referência, resolução, faixa temporal e line art. Guardar as duas saídas lado a lado; não misturar seus pixels automaticamente. Comparar:
- fidelidade aos contornos e poses originais;
- estabilidade das cores de Mickey, Minnie e personagens secundários;
- distinção entre personagens, objetos e cenário;
- ausência de vazamentos, halos, manchas e detalhes inventados;
- continuidade em quadros consecutivos, inclusive em movimentos rápidos.

LVCD é a candidata principal por ser explicitamente voltada à colorização de line art em vídeo. AnimeColor é o comparativo independente. Nenhuma das duas substitui a direção de arte nem garante, sem revisão, uma pintura final correta.

### 2. Bíblia de cores e pintura por elemento
Após escolher a melhor base, fixar uma paleta por personagem e por tipo de objeto. No TVPaint, manter no mínimo as trilhas:
- cenário/fundo;
- Mickey;
- Minnie;
- animais/personagens secundários — subdivididos quando houver movimento independente;
- objetos/utensílios/veículos;
- água, fumaça, sombras e efeitos;
- line art original por cima da pintura.

Personagens não devem compartilhar uma única camada com o cenário. Objetos que se movem separadamente não devem ser fundidos numa só pintura.

### 3. Propagação no EbSynth
Usar o vídeo/quadros originais como guia. Propagar cada camada transparente separadamente. Escolher quadros-chave em poses claras, corrigir os quadros onde a propagação falhar e adicionar novos quadros-chave quando o personagem mudar de pose, ficar ocluído ou cruzar outro elemento. A documentação oficial do EbSynth recomenda dividir elementos com movimento independente em trilhas distintas e usar quadros-chave com fundo transparente.

### 4. Composição e preservação
Compor fundo, objetos e personagens na ordem correta; recolocar os traços originais por cima; verificar contornos, halos e mudanças de cor. Só então remuxar a faixa de áudio original e validar todos os quadros, duração e sincronismo.

## Portão de qualidade — não publicar antes de passar

O primeiro teste deve ser uma única cena curta e representativa. A equipe deve revisar a sequência inteira, não só uma folha de contato. Reprovar se:
- as cores de um personagem mudarem entre quadros sem motivo;
- tinta de um elemento invadir outro;
- o desenho original for redesenhado, deformado ou perder detalhes;
- o fundo receber cores de personagens ou vice-versa;
- houver cintilação, rastros, duplicação ou bordas coloridas.

A prévia antiga do DDColor fica classificada como **teste reprovado/arquivo de referência**, não como padrão visual nem como base para a renderização final.

## Limitações reais de execução

- Os repositórios públicos do LVCD e AnimeColor exigem ambiente de IA com CUDA e checkpoints próprios. LVCD documenta Python 3.10, pesos SVD e pesos LVCD; seu notebook de inferência usa cuda:0. AnimeColor documenta Python 3.10, checkpoints próprios e seu exemplo de inferência também usa CUDA.
- Os runners padrão gratuitos do GitHub Actions para repositórios públicos oferecem CPU e memória convencional, não GPU CUDA. Runners maiores com GPU são uma opção de planos Team/Enterprise. Portanto, o GitHub Actions pode preparar, validar e empacotar cenas, mas não deve fingir executar esses modelos em CPU como se fosse uma renderização profissional.
- TVPaint é software de pintura desktop e EbSynth tem seu próprio fluxo de pintura/propagação. Essas etapas precisam de uso real das ferramentas; o workflow não deve gerar arquivos fictícios ou declarar uma etapa manual como concluída.
- A execução antiga do DDColor foi separada do novo fluxo. Nenhum MP4 integral deve ser publicado automaticamente a partir dela.

## Referências oficiais

- LVCD: https://github.com/luckyhzt/LVCD
- Artigo LVCD: https://arxiv.org/abs/2409.12960
- AnimeColor: https://github.com/IamCreateAI/AnimeColor
- Artigo AnimeColor: https://arxiv.org/abs/2507.20158
- TVPaint Professional: https://tvpaint.com/en/products/professional
- Manual TVPaint — camadas: https://doc.tvpaint.com/docs/interface/layer-stack-overview
- EbSynth: https://ebsynth.com/
- EbSynth — boas práticas de trilhas/quadros-chave: https://ebsynth.com/advanced-settings-guide
- GitHub Actions — runners padrão e GPU larger runners: https://docs.github.com/en/actions/reference/runners/github-hosted-runners

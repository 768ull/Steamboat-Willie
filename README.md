# Steamboat Willie — projeto de preservação e colorização

O vídeo original permanece preservado na seção **Versões** (Release SBW).

## Nova estratégia de colorização

A prévia DDColor anterior foi reprovada e não é o padrão visual deste projeto. A nova estratégia usa:
- **LVCD** e **AnimeColor** para gerar propostas de colorização temporal sob as mesmas referências;
- **TVPaint Animation Professional** para direção de arte, paletas e pintura separada por personagem/objeto;
- **EbSynth** para propagar as pinturas de cada trilha pela sequência.

Leia o plano completo em [docs/ANIMATION_COLORIZATION_PIPELINE.md](docs/ANIMATION_COLORIZATION_PIPELINE.md).

O workflow [Prepare layered artist package](.github/workflows/prepare-artist-package.yml) prepara quadros originais, quadros-chave, trilhas RGBA independentes e line art em separado. Esse pacote é material de produção, não uma colorização pronta.

A etapa de IA LVCD/AnimeColor exige GPU CUDA e pesos oficiais. As etapas de pintura e correção exigem os programas de animação correspondentes. A renderização final só deve ser publicada após inspeção visual da sequência inteira.

## Original

[Release SBW — vídeo original e arquivos associados](https://github.com/768ull/Steamboat-Willie/releases/tag/SBW)

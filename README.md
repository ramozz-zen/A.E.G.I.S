<div align="center">

# A.E.G.I.S

**Tradutor em Tempo Real do Alfabeto Manual da Língua Gestual Portuguesa (LGP)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/edge/mediapipe)
[![LGP](https://img.shields.io/badge/LGP-Alfabeto%20A%E2%80%93Z-34D681?style=for-the-badge)](#alfabeto-manual-lgp-suportado)

*Reconhecimento de gestos da LGP (A–Z) através de visão por computador, análise geométrica 3D, estabilização temporal e interface minimalista focada na câmara.*

<br />

<img src="assets/interface_preview.png" alt="Pré-visualização da interface A.E.G.I.S" width="90%" />

</div>

---

## Sobre o Projeto

O **A.E.G.I.S** é uma aplicação desenvolvida no âmbito da **Prova de Aptidão Profissional (PAP)** que traduz, em tempo real, os gestos do **Alfabeto Manual da Língua Gestual Portuguesa (LGP)** captados pela webcam para texto escrito no ecrã.

Ao contrário de classificadores genéricos baseados em ASL (língua gestual americana), o motor de reconhecimento do A.E.G.I.S foi construído e calibrado especificamente para corresponder **letra a letra (A–Z)** às configurações oficiais da LGP.

---

## Funcionalidades Principais

- **Alfabeto LGP Completo (A–Z):** Classificador geométrico 3D calibrado para as 26 letras da tabela oficial da LGP, preservando a orientação espacial da mão e funcionando tanto com a mão direita como com a esquerda.
- **Correção Isotrópica + Landmarks 3D:** Utiliza os 21 pontos da mão do MediaPipe (`hand_landmarks` e `hand_world_landmarks`) com correção de proporção (`aspect_ratio`) para manter a precisão em câmaras 16:9 e 4:3.
- **Modo Silencioso e Estabilização Temporal:** Filtro adaptativo de suavização de landmarks + janela deslizante com votação maioritária e deteção de movimento rápido, evitando letras acidentais durante transições entre gestos.
- **Interface Moderna (Camera-First HUD):** Câmara em HD widescreen (`1280×720`) a ocupar praticamente todo o ecrã, com elementos flutuantes translúcidos, anel radial de progresso e botões compactos.
- **Tabela LGP Interativa (`[H]`):** Painel flutuante opcional com a tabela oficial do alfabeto que destaca **em tempo real** a célula correspondente à letra que o utilizador está a fazer.
- **Arquitetura Híbrida Extensível:** Funciona imediatamente sem treino prévio, mas carrega automaticamente modelos supervisionados (`lgp_model.joblib` ou `lgp_gesture_recognizer.task`) caso sejam colocados na pasta do projeto.

---

## Como Funciona

```mermaid
flowchart LR
    A["Webcam HD 16:9"] --> B["MediaPipe\n21 Landmarks 3D"]
    B --> C["Suavização Adaptativa\n(LandmarkSmoother)"]
    C --> D["Classificador LGP\nGeométrico 3D / ML"]
    D --> E["Estabilizador Temporal\n(Modo Silencioso)"]
    E --> F["Interface HUD\nTexto + Tabela LGP"]
```

### Sistema Visual Semafórico

| Estado | Cor | Significado |
| :--- | :---: | :--- |
| **Modo Silencioso** | Cinzento | Sem mão detetada, mão em movimento rápido ou gesto indefinido. |
| **A Estabilizar** | Âmbar | Gesto reconhecido em formação — o anel radial enche enquanto confirma a estabilidade. |
| **Validado** | Verde Esmeralda | Letra confirmada com elevada confiança e adicionada ao texto traduzido. |

---

## Instalação e Execução

### Pré-requisitos

- **Python 3.10 ou superior** (testado em Python 3.14)
- **Webcam** funcional

### Passo a passo

1. **Clonar o repositório:**
   ```bash
   git clone https://github.com/ramozz-zen/A.E.G.I.S.git
   cd A.E.G.I.S
   ```

2. **Instalar as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Executar a aplicação:**
   ```bash
   python main.py
   ```

---

## Controlos e Atalhos

Todos os controlos funcionam tanto por **clique no dock inferior** como pelo **teclado**:

| Ação | Tecla | Descrição |
| :--- | :---: | :--- |
| **Espaço** | `Space` | Adiciona um espaço ao texto traduzido. |
| **Apagar** | `Backspace` | Apaga o último caráter escrito. |
| **Limpar** | `C` | Limpa todo o texto e reinicia o estabilizador. |
| **Alfabeto LGP** | `H` | Mostra/oculta a tabela oficial com destaque ao vivo da letra. |
| **Sair** | `Esc` ou `/` | Encerra a aplicação e liberta a câmara com segurança. |

---

## Estrutura do Projeto

| Ficheiro / Pasta | Responsabilidade |
| :--- | :--- |
| `main.py` | Ponto de entrada da aplicação: captura da webcam HD, ciclo de inferência, teclado e rato. |
| `lgp_classifier.py` | Classificador híbrido LGP (A–Z) com pontuação contínua 3D e suporte opcional a `.joblib` / `.task`. |
| `feature_engineering.py` | Extração de características preservando orientação espacial, velocidade da mão e `LandmarkSmoother`. |
| `stabilizer.py` | Máquina de estados finita com janela deslizante, histerese e cooldown de repetição. |
| `ui_renderer.py` | Renderização da interface Camera-First HUD, vidro fosco, anel radial e destaque da tabela LGP. |
| `config.py` | Configurações centralizadas de câmara, limiares de precisão, paleta de cores e grelha da tabela. |
| `assets/lgp_alphabet.jpg` | Tabela oficial de referência do Alfabeto Manual da LGP. |
| `gesture_recognizer.task` | Modelo pré-treinado MediaPipe para deteção dos 21 landmarks da mão. |
| `requirements.txt` | Lista de bibliotecas Python necessárias. |

---

## Alfabeto Manual LGP Suportado

Todas as regras de reconhecimento estão alinhadas com a tabela de referência incluída na aplicação:

<div align="center">
  <img src="assets/lgp_alphabet.jpg" alt="Tabela Oficial do Alfabeto Manual LGP" width="520" />
</div>

---

## Uso de Modelos Treinados (Opcional)

O classificador em `lgp_classifier.py` segue automaticamente esta ordem de prioridade ao arrancar:

1. `lgp_model.joblib` — Modelo supervisionado Scikit-learn (RandomForest, SVM, MLP, etc.) treinado com features de `feature_engineering.py`.
2. `lgp_gesture_recognizer.task` — Modelo MediaPipe GestureRecognizer treinado especificamente para LGP.
3. **Classificador Geométrico 3D (padrão)** — Funciona imediatamente sem ficheiros extra.

---

<div align="center">
  <sub>Desenvolvido para a Prova de Aptidão Profissional (PAP) — <strong>A.E.G.I.S</strong></sub>
</div>

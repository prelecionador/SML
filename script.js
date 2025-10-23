// script.js

// ---------------- Dataset Mais Robusto ----------------
let corpus = [
    // Positivo
    "eu estou muito feliz hoje", "o dia está lindo e bom", "estou animado para este projeto",
    "que bom que você veio", "a vida é maravilhosa e alegre", "me sinto ótimo e energizado",
    "isso foi excelente para mim", "uma notícia fantástica para nós", "tudo certo e funcionando bem",
    "vamos sorrir mais e aprender", "você é uma pessoa incrível",

    // Negativo
    "eu estou muito triste hoje", "o dia está ruim e péssimo", "estou cansado de todo este trabalho",
    "que chato que não deu", "isso me deixou mal e irritado", "me sinto péssimo e esgotado",
    "isso foi horrível para todos", "uma notícia terrível e ruim", "nada certo e dando errado",
    "precisamos reclamar menos agora", "você é uma pessoa egoísta",

    // Neutro (Para adicionar complexidade e contexto)
    "eu vou sair agora", "a caneca está na mesa", "o gato comeu o peixe",
    "eu preciso comprar pão", "qual é o seu nome", "dois mais dois é quatro",
    "ele abriu a porta devagar"
];

let words = [];
let word2idx = {};
let idx2word = {};
const seqLen = 2; // Tamanho da sequência de entrada (2 palavras)
let model;
let modelReady = false;
let newWordsFound = []; // Armazena as novas palavras para adição

// Palavras-chave para análise de sentimento
const positiveWords = ["feliz", "bom", "animado", "maravilhosa", "alegre", "ótimo", "excelente", "fantástica", "incrível", "lindo", "sorrir"];
const negativeWords = ["triste", "cansado", "mal", "ruim", "péssimo", "chato", "irritado", "esgotado", "horrível", "terrível", "egoísta", "trabalho", "reclamar"];


// ---------------- Inicialização e Treinamento ----------------

function initVocab() {
    // Cria um vocabulário único de todas as palavras do corpus, ADICIONANDO <UNK>
    words = Array.from(new Set(corpus.join(' ').split(' ').concat(["<UNK>"])));
    word2idx = {}; idx2word = {};
    words.forEach((w,i)=>{ word2idx[w]=i; idx2word[i]=w; });
    console.log(`Vocabulário inicializado com ${words.length} palavras.`);
}

function tokenize(sentence, updateNewWords=false) {
    // Converte uma frase em uma sequência de índices
    const tokens = sentence.split(' ').map(w => {
        if (word2idx[w] !== undefined) {
            return word2idx[w];
        } else {
            if(updateNewWords) newWordsFound.push(w); // Adiciona a nova palavra à lista
            return word2idx["<UNK>"]; // Retorna UNK
        }
    });
    return tokens;
}

function buildDataset() {
    let xs = [], ys = [];
    corpus.forEach(sentence => {
        const tokens = sentence.split(' ');
        // Cria pares de (seqLen palavras de entrada) -> (1 palavra de saída)
        for(let i=0;i<tokens.length-seqLen;i++){
            // Mapeia para índices, usando a função tokenize, mas aqui é seguro usar word2idx diretamente no dataset
            const xSeq = tokens.slice(i,i+seqLen).map(w=>word2idx[w] || word2idx["<UNK>"]);
            const yWord = word2idx[tokens[i+seqLen]] || word2idx["<UNK>"];
            xs.push(xSeq);
            ys.push(yWord);
        }
    });
    if (xs.length === 0) {
        console.warn("Dataset vazio. Verifique o corpus ou o seqLen.");
        return { xsTensor: null, ysTensor: null };
    }
    return {
        xsTensor: tf.tensor2d(xs, [xs.length, seqLen], 'int32'),
        ysTensor: tf.oneHot(tf.tensor1d(ys,'int32'), words.length) // Saída como vetor One-Hot
    };
}

function buildModel() {
    // Cria o modelo LSTM sequencial (DEVE ser refeito se o tamanho do vocabulário mudar!)
    model = tf.sequential();
    model.add(tf.layers.embedding({inputDim: words.length, outputDim: 16, inputLength: seqLen}));
    model.add(tf.layers.lstm({units:32}));
    model.add(tf.layers.dense({units: words.length, activation:'softmax'})); // Saída = Probabilidade de cada palavra
    model.compile({loss:'categoricalCrossentropy', optimizer:'adam', metrics:['accuracy']});
    console.log("Modelo construído/reconstruído com novo vocabulário.");
}

async function trainModel() {
    modelReady = false; // Define como falso durante o treinamento
    document.getElementById('output').innerText = "Treinando modelo... Aguarde ⏳";
    document.getElementById('newWordSection').style.display = 'none'; // Esconde a seção de nova palavra
    newWordsFound = [];

    initVocab();
    buildModel();
    const {xsTensor, ysTensor} = buildDataset();

    if (xsTensor && ysTensor) {
        // Treina o modelo
        await model.fit(xsTensor, ysTensor, {epochs:300, shuffle: true});
        modelReady = true;
        document.getElementById('output').innerText = "Modelo treinado! Pronto para Prever e Analisar.";
        tf.dispose([xsTensor, ysTensor]); // Libera memória
    } else {
        document.getElementById('output').innerText = "Erro: Dataset vazio. Modelo não treinado.";
    }
}

// Inicia o treinamento automaticamente
trainModel();

// ---------------- Funcionalidade de Adição e Retreinamento ----------------

function checkForNewWords(text) {
    newWordsFound = []; // Limpa antes de verificar
    const wordsInInput = new Set(text.split(' '));
    
    wordsInInput.forEach(word => {
        if (word2idx[word] === undefined) {
            newWordsFound.push(word);
        }
    });

    if (newWordsFound.length > 0) {
        // Mostra a seção de retreinamento
        document.getElementById('newWordLabel').innerText = `Palavra(s) desconhecida(s) encontrada(s): "${newWordsFound.join(', ')}".`;
        document.getElementById('newWordSection').style.display = 'block';
    } else {
        document.getElementById('newWordSection').style.display = 'none';
    }
}

async function addToCorpusAndRetrain() {
    const text = document.getElementById('textInput').value.toLowerCase().trim();
    
    if (newWordsFound.length > 0) {
        // Adiciona a frase inteira ao corpus para que o modelo aprenda o contexto da nova palavra
        corpus.push(text);
        document.getElementById('output').innerText = `Adicionando "${newWordsFound.join(', ')}" e retreinando...`;
        await trainModel();
    } else {
        document.getElementById('output').innerText = "Nenhuma palavra nova para adicionar.";
        document.getElementById('newWordSection').style.display = 'none';
    }
}

// ---------------- Implementação das Funcionalidades ----------------

async function predictNextWord() {
    if(!modelReady){ document.getElementById('output').innerText = "Modelo ainda treinando..."; return; }
    
    const text = document.getElementById('textInput').value.toLowerCase().trim();
    const tokens = text.split(' ');
    
    checkForNewWords(text); // Verifica e notifica sobre novas palavras

    if(tokens.length < seqLen){ document.getElementById('output').innerText = `ERRO: Digite pelo menos ${seqLen} palavras.`; return; }
    
    // Pega as últimas 'seqLen' palavras
    const inputSeq = tokens.slice(-seqLen).map(w => word2idx[w] !== undefined ? word2idx[w] : word2idx["<UNK>"]);
    
    const predTensor = model.predict(tf.tensor2d([inputSeq],[1,seqLen]));
    const predIdx = (await predTensor.argMax(-1).data())[0];
    
    document.getElementById('output').innerText = `Próxima palavra prevista: "${idx2word[predIdx]}"`;
}

async function classifySentiment() {
    if(!modelReady){ document.getElementById('output').innerText = "Modelo ainda treinando..."; return; }
    
    const text = document.getElementById('textInput').value.toLowerCase().trim();
    const inputWords = text.split(' ');
    const tokens = tokenize(text);
    
    checkForNewWords(text); // Verifica e notifica sobre novas palavras
    
    let score = 0;
    
    // 1. Scaneia a própria frase de entrada (detecção direta de palavras-chave)
    inputWords.forEach(word => {
        if (positiveWords.includes(word)) score += 5;
        if (negativeWords.includes(word)) score -= 5;
    });

    // 2. Aplica a lógica baseada na previsão do modelo LSTM (se houver contexto suficiente)
    if(tokens.length >= seqLen) {
        for(let i=0; i<tokens.length-seqLen; i++){
            const inputSeq = tokens.slice(i,i+seqLen);
            
            const predTensor = model.predict(tf.tensor2d([inputSeq],[1,seqLen]));
            const predData = await predTensor.data();
            
            const sortedIdx = Array.from(predData).map((p,i)=>[p,i]).sort((a,b)=>b[0]-a[0]);
            const topWord = idx2word[sortedIdx[0][1]];
            
            if(positiveWords.includes(topWord)) score++;
            if(negativeWords.includes(topWord)) score--;
        }
    }

    const sentiment = score > 0 ? "POSITIVO 😊" : score < 0 ? "NEGATIVO 😞" : "NEUTRO 😐";
    document.getElementById('output').innerText = `Análise de Sentimento (Score: ${score}): ${sentiment}`;
}

async function generateResponse() {
    if(!modelReady){ document.getElementById('output').innerText = "Modelo ainda treinando..."; return; }
    
    const text = document.getElementById('textInput').value.toLowerCase().trim();
    let tokens = text.split(' ');
    
    checkForNewWords(text); // Verifica e notifica sobre novas palavras

    if(tokens.length < seqLen){ document.getElementById('output').innerText = `ERRO: Digite pelo menos ${seqLen} palavras.`; return; }

    let response = [];
    // Começa a geração com as últimas 'seqLen' palavras
    let context = tokens.slice(-seqLen);

    for(let i=0;i<3;i++){
        // Tokeniza o contexto (usando UNK para novas palavras se o retreinamento não foi feito)
        const inputSeq = context.map(w => word2idx[w] !== undefined ? word2idx[w] : word2idx["<UNK>"]);
        
        // Previsão
        const predTensor = model.predict(tf.tensor2d([inputSeq],[1,seqLen]));
        const predData = await predTensor.data();
        const sortedIdx = Array.from(predData).map((p,i)=>[p,i]).sort((a,b)=>b[0]-a[0]);
        const nextWord = idx2word[sortedIdx[0][1]];
        
        response.push(nextWord);
        
        // Atualiza o contexto (Remove a primeira e adiciona a nova palavra)
        context = context.slice(1).concat(nextWord);
    }

    document.getElementById('output').innerText = `Resposta gerada: "${response.join(' ')}"`;
}
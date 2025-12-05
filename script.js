// --- CONFIGURATION FINALE ET CORRIGÉE ---
// Le nom du dossier que vous avez exporté avec le modèle PRÉCIS (Adam/ReLU/128)
const MODEL_FOLDER = 'mon_modele_tfjs_pour_web_final_precise';
const MODEL_URL = `http://localhost:8000/${MODEL_FOLDER}/model.json`; 
// NOUVEAU NOM DE CACHE pour éviter l'ancienne version faible du modèle
const CACHE_NAME = 'indexeddb://mon_modele_precise_v1'; 

const INPUT_SIZE = 28; 
let model;
let canvas, ctx;
let previewCanvas, previewCtx; // Pour la visualisation 28x28
let isDrawing = false;
let predictionTimeout; // Pour la prédiction en temps réel

// --- 1. CHARGEMENT DU MODÈLE (AVEC CACHE CORRIGÉ) ---

async function init() {
    try {
        // Tente de charger la version précise depuis le cache
        model = await tf.loadLayersModel(CACHE_NAME);
        console.log("Modèle MNIST précis chargé avec succès depuis le cache.");
        document.querySelector('h1').textContent += " (PRÊT)";
        setupCanvas(); 
    } catch (error) {
        console.log("Cache vide ou obsolète, chargement depuis le serveur...");
        try {
            // Charger depuis le serveur (le chemin est corrigé)
            model = await tf.loadLayersModel(MODEL_URL);
            // Sauvegarder dans le nouveau cache pour les chargements futurs
            await model.save(CACHE_NAME);
            console.log("Modèle MNIST précis chargé avec succès et mis en cache.");
            document.querySelector('h1').textContent += " (PRÊT)";
            setupCanvas(); 
        } catch (serverError) {
            console.error("Erreur critique lors du chargement du modèle :", serverError);
            document.getElementById('resultat').innerHTML = `<h3>Erreur Critique:</h3><p>Impossible de charger le modèle. Vérifiez le chemin <code>${MODEL_URL}</code> et que le serveur HTTP est lancé au bon endroit.</p>`;
        }
    }
}


// --- 2. GESTION DU DESSIN (AVEC NOUVEAUX ÉLÉMENTS) ---

function setupCanvas() {
    canvas = document.getElementById('draw-canvas');
    if (!canvas) {
        console.error("Canvas 'draw-canvas' non trouvé!");
        return;
    }
    ctx = canvas.getContext('2d');
    
    // NOUVEAU : Initialisation du petit canvas de prévisualisation (optionnel)
    previewCanvas = document.getElementById('preview-canvas');
    if (previewCanvas) {
        previewCtx = previewCanvas.getContext('2d');
    }
    
    // Paramètres du pinceau...
    ctx.lineWidth = 15; 
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#000000'; 
    
    clearCanvas(); 
    
    // Gestion des événements (prédiction au relâchement de la souris)
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mouseup', stopDrawing); 
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseout', stopDrawing);
}

function startDrawing(e) {
    isDrawing = true;
    ctx.beginPath();
    draw(e);
}

function stopDrawing() {
    isDrawing = false;
    // Déclencher la prédiction une fois le dessin terminé
    if (model) {
        // Déclenche predictDigit après un petit délai (pour plus de stabilité)
        clearTimeout(predictionTimeout);
        predictionTimeout = setTimeout(predictDigit, 200); 
    }
}

function draw(e) {
    if (!isDrawing) return;
    
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
}

window.clearCanvas = function() {
    if (!ctx) return; 
    
    // Nettoyage du canvas principal
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    // Nettoyage du canvas de prévisualisation (optionnel)
    if (previewCtx && previewCanvas) {
        previewCtx.fillStyle = 'white';
        previewCtx.fillRect(0, 0, previewCanvas.width, previewCanvas.height);
    }
    
    ctx.beginPath();
    
    document.getElementById('resultat').innerHTML = "<p>Dessinez un chiffre (0 à 9) et l'IA prédira automatiquement.</p>";
    
    // Réinitialiser le grand affichage (optionnel)
    const mainDisplay = document.getElementById('main-result-display');
    if (mainDisplay) {
        mainDisplay.textContent = '?';
    }
}


// --- 3. PRÉDICTION et PRÉPARATION DE L'IMAGE (AVEC VISUALISATION) ---

window.predictDigit = async function() {
    if (!model) return;

    // tf.tidy garantit que tous les Tensors créés à l'intérieur seront nettoyés
    const tensor = tf.tidy(() => {
        const pCanvas = document.createElement('canvas');
        pCanvas.width = INPUT_SIZE;
        pCanvas.height = INPUT_SIZE;
        const pCtx = pCanvas.getContext('2d');
        
        // 1. Redimensionner le contenu du grand canvas dans le petit canvas temporaire
        pCtx.drawImage(canvas, 0, 0, INPUT_SIZE, INPUT_SIZE);
        
        // 2. Visualiser l'image 28x28 (ce que l'IA voit) - optionnel
        const imageData = pCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
        if (previewCtx && previewCanvas) {
            previewCtx.putImageData(imageData, 0, 0);
        }
        
        // 3. Transformer l'image en Tensor
        let imgTensor = tf.browser.fromPixels(pCanvas, 1); 
        
        // 4. Normalisation et Inversion des couleurs (noir sur fond blanc -> blanc sur fond noir)
        imgTensor = imgTensor.toFloat().div(255.0);
        imgTensor = tf.scalar(1).sub(imgTensor); 
        
        // 5. Mise en forme [1, 784]
        return imgTensor.flatten().expandDims(0);
    });

    const prediction = model.predict(tensor);
    const probabilities = await prediction.data();
    displayResults(probabilities);
    
    // Nettoyage de la mémoire du Tensor d'entrée et de la prédiction
    tf.dispose(tensor);
    tf.dispose(prediction);
    console.log('Tenseurs en mémoire (Après nettoyage) : ', tf.memory().numTensors);
}

// --- 4. AFFICHAGE DE LA VISUALISATION PÉDAGOGIQUE (AMÉLIORÉE) ---

function displayResults(probabilities) {
    let resultHTML = '<h3>Décision de l\'IA :</h3>';
    let maxProb = 0;
    let predictedDigit = -1;

    // Trouver la prédiction la plus élevée
    probabilities.forEach((prob, index) => {
        if (prob > maxProb) {
            maxProb = prob;
            predictedDigit = index;
        }
    });
    
    // Mise à jour du grand affichage du résultat (optionnel)
    const mainDisplay = document.getElementById('main-result-display');
    if (mainDisplay) {
        mainDisplay.textContent = predictedDigit !== -1 ? predictedDigit : '?';
    }

    // Construire l'affichage des barres de probabilité
    for (let i = 0; i <= 9; i++) {
        const probPercent = (probabilities[i] * 100).toFixed(2);
        const isPredicted = (i === predictedDigit) ? 'font-weight: bold; color: green;' : '';

        resultHTML += `
            <div class="prediction-label" style="${isPredicted}">
                Chiffre **${i}** : 
                <span>${probPercent}%</span>
            </div>
            <div class="prediction-bar">
                <div class="prediction-fill" style="width: ${probPercent}%;"></div>
            </div>
        `;
    }

    document.getElementById('resultat').innerHTML = resultHTML;
}

// --- DÉMARRAGE DE L'APPLICATION ---
window.onload = function() {
    init();
};
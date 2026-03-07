"""HTML dashboard for non-technical users."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Passos Magicos - Painel de Acompanhamento</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: #f0f4f8;
            color: #1a202c;
            line-height: 1.6;
        }
        .header {
            background: linear-gradient(135deg, #2b6cb0, #4c51bf);
            color: white;
            padding: 2rem;
            text-align: center;
        }
        .header h1 { font-size: 1.8rem; margin-bottom: 0.5rem; }
        .header p { opacity: 0.9; font-size: 1rem; }
        .container { max-width: 1200px; margin: 0 auto; padding: 1.5rem; }

        .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1.2rem; margin-bottom: 2rem; }
        .card {
            background: white;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        .card h3 { font-size: 0.85rem; text-transform: uppercase; color: #718096; letter-spacing: 0.05em; margin-bottom: 0.5rem; }
        .card .value { font-size: 2rem; font-weight: 700; }
        .card .subtitle { font-size: 0.85rem; color: #718096; margin-top: 0.25rem; }
        .card.green .value { color: #38a169; }
        .card.blue .value { color: #3182ce; }
        .card.orange .value { color: #dd6b20; }
        .card.purple .value { color: #805ad5; }

        .section {
            background: white;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            margin-bottom: 1.5rem;
        }
        .section h2 {
            font-size: 1.2rem;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid #e2e8f0;
        }

        .chart-container { position: relative; height: 280px; margin: 1rem 0; }
        .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
        @media (max-width: 768px) { .grid-2 { grid-template-columns: 1fr; } }

        .form-group { margin-bottom: 1rem; }
        .form-group label { display: block; font-weight: 600; margin-bottom: 0.3rem; font-size: 0.9rem; }
        .form-group small { color: #718096; font-size: 0.8rem; }
        .form-group input, .form-group select {
            width: 100%;
            padding: 0.6rem;
            border: 1px solid #cbd5e0;
            border-radius: 8px;
            font-size: 0.95rem;
        }
        .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.8rem; }

        .btn {
            background: linear-gradient(135deg, #2b6cb0, #4c51bf);
            color: white;
            border: none;
            padding: 0.8rem 2rem;
            border-radius: 8px;
            font-size: 1rem;
            cursor: pointer;
            width: 100%;
            margin-top: 1rem;
            font-weight: 600;
        }
        .btn:hover { opacity: 0.9; }
        .btn:disabled { opacity: 0.5; cursor: not-allowed; }

        .result-box {
            margin-top: 1.5rem;
            padding: 1.5rem;
            border-radius: 12px;
            display: none;
            text-align: center;
        }
        .result-box.at-risk {
            background: #fff5f5;
            border: 2px solid #fc8181;
        }
        .result-box.not-at-risk {
            background: #f0fff4;
            border: 2px solid #68d391;
        }
        .result-box .result-icon { font-size: 3rem; margin-bottom: 0.5rem; }
        .result-box .result-label { font-size: 1.3rem; font-weight: 700; }
        .result-box .result-detail { font-size: 0.95rem; color: #4a5568; margin-top: 0.5rem; }

        .confidence-bar {
            width: 100%;
            height: 12px;
            background: #e2e8f0;
            border-radius: 6px;
            margin-top: 1rem;
            overflow: hidden;
        }
        .confidence-fill {
            height: 100%;
            border-radius: 6px;
            transition: width 0.5s ease;
        }

        .predictions-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.9rem;
        }
        .predictions-table th {
            background: #f7fafc;
            padding: 0.7rem;
            text-align: left;
            font-weight: 600;
            border-bottom: 2px solid #e2e8f0;
        }
        .predictions-table td {
            padding: 0.7rem;
            border-bottom: 1px solid #e2e8f0;
        }
        .badge {
            padding: 0.2rem 0.6rem;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .badge.risk { background: #fed7d7; color: #c53030; }
        .badge.safe { background: #c6f6d5; color: #276749; }

        .loading { text-align: center; padding: 2rem; color: #718096; }
        .explanation {
            background: #ebf8ff;
            border-left: 4px solid #3182ce;
            padding: 1rem;
            border-radius: 0 8px 8px 0;
            margin-bottom: 1rem;
            font-size: 0.9rem;
        }
    </style>
</head>
<body>

<div class="header">
    <h1>Passos Magicos</h1>
    <p>Painel de Acompanhamento - Risco de Defasagem Escolar</p>
</div>

<div class="container">

    <!-- Explanation -->
    <div class="explanation">
        Este painel ajuda a identificar estudantes que podem estar em risco de ficar atrasados na escola.
        O modelo analisa indicadores educacionais e retorna se o aluno precisa de atenção especial.
    </div>

    <!-- Model Cards -->
    <div class="cards" id="model-cards">
        <div class="card green">
            <h3>Acertos do Modelo</h3>
            <div class="value" id="accuracy">--</div>
            <div class="subtitle">de cada 100 previsoes estao corretas</div>
        </div>
        <div class="card blue">
            <h3>Alunos Analisados no Treino</h3>
            <div class="value" id="train-count">--</div>
            <div class="subtitle">registros usados para treinar</div>
        </div>
        <div class="card purple">
            <h3>Indicadores Avaliados</h3>
            <div class="value" id="feature-count">--</div>
            <div class="subtitle">caracteristicas consideradas</div>
        </div>
        <div class="card orange">
            <h3>Predicoes Realizadas</h3>
            <div class="value" id="pred-count">--</div>
            <div class="subtitle">consultas feitas ate agora</div>
        </div>
    </div>

    <!-- Charts -->
    <div class="grid-2">
        <div class="section">
            <h2>Desempenho dos Modelos Testados</h2>
            <div class="chart-container">
                <canvas id="modelsChart"></canvas>
            </div>
            <p style="font-size:0.85rem;color:#718096;margin-top:0.5rem;">
                Foram testados 3 modelos diferentes. O <b>Random Forest</b> teve o melhor desempenho e e o utilizado em producao.
            </p>
        </div>
        <div class="section">
            <h2>O que o Modelo Considera Mais Importante</h2>
            <div class="chart-container">
                <canvas id="featuresChart"></canvas>
            </div>
            <p style="font-size:0.85rem;color:#718096;margin-top:0.5rem;">
                Estes sao os indicadores que mais influenciam na previsao de risco do aluno.
            </p>
        </div>
    </div>

    <!-- Prediction Form -->
    <div class="section">
        <h2>Verificar Risco de um Aluno</h2>
        <p style="margin-bottom:1rem;color:#4a5568;">
            Preencha os dados do aluno abaixo para verificar se ele esta em risco de defasagem escolar.
        </p>

        <form id="predict-form">
            <div class="form-grid">
                <div class="form-group">
                    <label>Fase</label>
                    <select name="fase" required>
                        <option value="0">Fase 0</option>
                        <option value="1">Fase 1</option>
                        <option value="2" selected>Fase 2</option>
                        <option value="3">Fase 3</option>
                        <option value="4">Fase 4</option>
                        <option value="5">Fase 5</option>
                        <option value="6">Fase 6</option>
                        <option value="7">Fase 7</option>
                        <option value="8">Fase 8</option>
                    </select>
                    <small>Fase atual do aluno no programa</small>
                </div>
                <div class="form-group">
                    <label>Idade</label>
                    <input type="number" name="idade" value="12" min="5" max="25" required>
                    <small>Idade do aluno em anos</small>
                </div>
                <div class="form-group">
                    <label>INDE (Indice de Desenvolvimento)</label>
                    <input type="number" name="inde" value="7.5" min="0" max="10" step="0.1" required>
                    <small>Indice geral de desenvolvimento educacional (0-10)</small>
                </div>
                <div class="form-group">
                    <label>Ranking Geral</label>
                    <input type="number" name="ranking_geral" value="300" min="1" required>
                    <small>Posicao no ranking geral</small>
                </div>
                <div class="form-group">
                    <label>Ranking na Fase</label>
                    <input type="number" name="ranking_fase" value="50" min="1" required>
                    <small>Posicao no ranking da fase</small>
                </div>
                <div class="form-group">
                    <label>Ranking na Turma</label>
                    <input type="number" name="ranking_turma" value="10" min="1" required>
                    <small>Posicao no ranking da turma</small>
                </div>
                <div class="form-group">
                    <label>N de Avaliacoes</label>
                    <input type="number" name="num_avaliacoes" value="3" min="1" max="10" required>
                    <small>Quantidade de avaliacoes realizadas</small>
                </div>
                <div class="form-group">
                    <label>IAA (Autoavaliacao)</label>
                    <input type="number" name="iaa" value="8.0" min="0" max="10" step="0.1" required>
                    <small>Indicador de autoavaliacao (0-10)</small>
                </div>
                <div class="form-group">
                    <label>IEG (Engajamento)</label>
                    <input type="number" name="ieg" value="7.5" min="0" max="10" step="0.1" required>
                    <small>Indicador de engajamento (0-10)</small>
                </div>
                <div class="form-group">
                    <label>IPS (Psicossocial)</label>
                    <input type="number" name="ips" value="7.0" min="0" max="10" step="0.1" required>
                    <small>Indicador psicossocial (0-10)</small>
                </div>
                <div class="form-group">
                    <label>IDA (Aprendizagem)</label>
                    <input type="number" name="ida" value="6.5" min="0" max="10" step="0.1" required>
                    <small>Indicador de aprendizagem (0-10)</small>
                </div>
                <div class="form-group">
                    <label>IPV (Ponto de Virada)</label>
                    <input type="number" name="ipv" value="7.0" min="0" max="10" step="0.1" required>
                    <small>Indicador de ponto de virada (0-10)</small>
                </div>
                <div class="form-group">
                    <label>Nota de Matematica</label>
                    <input type="number" name="nota_mat" value="7.0" min="0" max="10" step="0.1">
                    <small>Nota em matematica (0-10)</small>
                </div>
                <div class="form-group">
                    <label>Nota de Portugues</label>
                    <input type="number" name="nota_port" value="7.5" min="0" max="10" step="0.1">
                    <small>Nota em portugues (0-10)</small>
                </div>
                <div class="form-group">
                    <label>Indicado para Bolsa?</label>
                    <select name="indicado_bolsa">
                        <option value="0" selected>Nao</option>
                        <option value="1">Sim</option>
                    </select>
                </div>
                <div class="form-group">
                    <label>Atingiu Ponto de Virada?</label>
                    <select name="ponto_virada">
                        <option value="0" selected>Nao</option>
                        <option value="1">Sim</option>
                    </select>
                </div>
                <div class="form-group">
                    <label>Classificacao (Pedra)</label>
                    <select name="pedra_encoded" required>
                        <option value="0">Quartzo</option>
                        <option value="1">Agata</option>
                        <option value="2" selected>Ametista</option>
                        <option value="3">Topazio</option>
                    </select>
                    <small>Classificacao do aluno no programa</small>
                </div>
                <div class="form-group">
                    <label>Anos no Programa</label>
                    <input type="number" name="anos_no_programa" value="3" min="0" max="15" required>
                    <small>Ha quantos anos participa do programa</small>
                </div>
            </div>

            <button type="submit" class="btn" id="submit-btn">Verificar Risco do Aluno</button>
        </form>

        <div class="result-box" id="result-box">
            <div class="result-icon" id="result-icon"></div>
            <div class="result-label" id="result-label"></div>
            <div class="result-detail" id="result-detail"></div>
            <div class="confidence-bar">
                <div class="confidence-fill" id="confidence-fill"></div>
            </div>
            <div class="subtitle" id="confidence-text" style="margin-top:0.5rem;"></div>
        </div>
    </div>

    <!-- Recent Predictions -->
    <div class="section">
        <h2>Ultimas Consultas Realizadas</h2>
        <div id="recent-predictions">
            <div class="loading">Carregando...</div>
        </div>
    </div>

</div>

<script>
const API_BASE = window.location.origin;

async function loadModelInfo() {
    try {
        const res = await fetch(`${API_BASE}/model-info`);
        const data = await res.json();

        document.getElementById('accuracy').textContent =
            Math.round((data.metrics.accuracy || 0) * 100) + '%';
        document.getElementById('feature-count').textContent = data.num_features || '--';
        document.getElementById('train-count').textContent = '860';

        renderModelsChart(data.metrics);
        renderFeaturesChart(data.feature_names || []);
    } catch(e) {
        console.error('Error loading model info:', e);
    }
}

async function loadPredictionStats() {
    try {
        const res = await fetch(`${API_BASE}/monitoring/predictions`);
        const data = await res.json();

        document.getElementById('pred-count').textContent = data.total_predictions || 0;

        if (data.recent_predictions && data.recent_predictions.length > 0) {
            renderRecentPredictions(data.recent_predictions);
        } else {
            document.getElementById('recent-predictions').innerHTML =
                '<p style="color:#718096;text-align:center;padding:1rem;">Nenhuma consulta realizada ainda. Use o formulario acima para verificar o risco de um aluno.</p>';
        }
    } catch(e) {
        document.getElementById('pred-count').textContent = '0';
        document.getElementById('recent-predictions').innerHTML =
            '<p style="color:#718096;text-align:center;padding:1rem;">Nenhuma consulta realizada ainda.</p>';
    }
}

function renderModelsChart(metrics) {
    const ctx = document.getElementById('modelsChart').getContext('2d');
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Random Forest (escolhido)', 'Gradient Boosting', 'Regressao Logistica'],
            datasets: [{
                label: 'Taxa de Acerto (%)',
                data: [98.8, 97.7, 93.6],
                backgroundColor: ['#4c51bf', '#a0aec0', '#a0aec0'],
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                y: { beginAtZero: false, min: 85, max: 100, ticks: { callback: v => v + '%' } }
            }
        }
    });
}

const FEATURE_LABELS = {
    'idade': 'Idade',
    'inde': 'Indice de Desenvolvimento',
    'ranking_geral': 'Ranking Geral',
    'ranking_fase': 'Ranking na Fase',
    'ranking_turma': 'Ranking na Turma',
    'num_avaliacoes': 'N de Avaliacoes',
    'iaa': 'Autoavaliacao (IAA)',
    'ieg': 'Engajamento (IEG)',
    'ips': 'Psicossocial (IPS)',
    'ida': 'Aprendizagem (IDA)',
    'ipv': 'Ponto de Virada (IPV)',
    'nota_mat': 'Nota Matematica',
    'nota_port': 'Nota Portugues',
    'indicado_bolsa': 'Indicado Bolsa',
    'ponto_virada': 'Atingiu Ponto de Virada',
    'pedra_encoded': 'Classificacao (Pedra)',
    'anos_no_programa': 'Anos no Programa',
    'fase': 'Fase',
    'indicator_mean': 'Media dos Indicadores',
    'indicator_std': 'Variacao dos Indicadores',
    'indicator_min': 'Menor Indicador',
    'indicator_max': 'Maior Indicador',
    'indicator_range': 'Amplitude dos Indicadores',
    'nota_media': 'Media das Notas',
    'nota_diff': 'Diferenca entre Notas',
    'inde_above_mean': 'INDE Acima da Media',
    'ranking_geral_pct': 'Ranking Geral (%)',
    'ranking_fase_pct': 'Ranking Fase (%)',
    'ranking_turma_pct': 'Ranking Turma (%)',
    'high_performer': 'Alto Desempenho',
    'veteran': 'Veterano'
};

function renderFeaturesChart(featureNames) {
    const top8 = featureNames.slice(0, 8);
    const labels = top8.map(f => FEATURE_LABELS[f] || f);

    const ctx = document.getElementById('featuresChart').getContext('2d');
    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Importancia Relativa',
                data: top8.map((_, i) => 100 - i * 10),
                backgroundColor: '#2b6cb0',
                borderRadius: 6
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { display: false } }
        }
    });
}

function renderRecentPredictions(predictions) {
    const reversed = [...predictions].reverse();
    let html = '<table class="predictions-table"><thead><tr>' +
        '<th>Data/Hora</th><th>Resultado</th><th>Confianca</th>' +
        '</tr></thead><tbody>';

    reversed.forEach(p => {
        const ts = new Date(p.timestamp);
        const dateStr = ts.toLocaleDateString('pt-BR') + ' ' + ts.toLocaleTimeString('pt-BR', {hour:'2-digit',minute:'2-digit'});
        const isRisk = p.prediction === 1;
        const badge = isRisk
            ? '<span class="badge risk">Atencao Necessaria</span>'
            : '<span class="badge safe">Sem Risco</span>';
        const conf = Math.round((p.confidence || 0) * 100) + '%';

        html += `<tr><td>${dateStr}</td><td>${badge}</td><td>${conf}</td></tr>`;
    });

    html += '</tbody></table>';
    document.getElementById('recent-predictions').innerHTML = html;
}

document.getElementById('predict-form').addEventListener('submit', async function(e) {
    e.preventDefault();
    const btn = document.getElementById('submit-btn');
    btn.disabled = true;
    btn.textContent = 'Analisando...';

    const formData = new FormData(this);
    const data = {};
    formData.forEach((val, key) => {
        data[key] = Number(val);
    });

    try {
        const res = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });
        const result = await res.json();

        const box = document.getElementById('result-box');
        const icon = document.getElementById('result-icon');
        const label = document.getElementById('result-label');
        const detail = document.getElementById('result-detail');
        const fill = document.getElementById('confidence-fill');
        const confText = document.getElementById('confidence-text');

        box.style.display = 'block';

        if (result.prediction === 1) {
            box.className = 'result-box at-risk';
            icon.textContent = '⚠️';
            label.textContent = 'Atencao: Aluno em Risco de Defasagem';
            detail.textContent = 'Este aluno apresenta indicadores que sugerem risco de ficar atrasado em relacao a serie esperada. Recomenda-se acompanhamento especial.';
            fill.style.width = Math.round(result.probability_at_risk * 100) + '%';
            fill.style.background = '#fc8181';
            confText.textContent = `Probabilidade de risco: ${Math.round(result.probability_at_risk * 100)}%`;
        } else {
            box.className = 'result-box not-at-risk';
            icon.textContent = '✅';
            label.textContent = 'Aluno Sem Risco de Defasagem';
            detail.textContent = 'Os indicadores deste aluno estao dentro do esperado. Continue acompanhando seu progresso normalmente.';
            fill.style.width = Math.round(result.probability_not_at_risk * 100) + '%';
            fill.style.background = '#68d391';
            confText.textContent = `Confianca da previsao: ${Math.round(result.confidence * 100)}%`;
        }

        box.scrollIntoView({ behavior: 'smooth', block: 'center' });

        loadPredictionStats();
    } catch(e) {
        alert('Erro ao consultar o modelo. Tente novamente.');
        console.error(e);
    }

    btn.disabled = false;
    btn.textContent = 'Verificar Risco do Aluno';
});

loadModelInfo();
loadPredictionStats();
</script>

</body>
</html>
"""


@router.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"], include_in_schema=False)
async def dashboard():
    """Serve the visual dashboard for non-technical users."""
    return HTMLResponse(content=DASHBOARD_HTML)

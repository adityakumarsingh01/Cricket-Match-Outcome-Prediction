/**
 * IPL Win Predictor - Modern AI Analytics & UI Interaction Engine
 * Features:
 * 1. 3D Interactive Cricket Seam Particle Sphere (Canvas)
 * 2. 3D Perspective Card Tilt Micro-interactions
 * 3. Animated Circular SVG Probability Gauge
 * 4. Dynamic Run Rate Auto-Calculators & Presets
 * 5. Responsive Mobile Navigation
 */

document.addEventListener('DOMContentLoaded', () => {
    initThemeControls();
    initIntroAnimation();
    initHero3DCanvas();
    init3DCardTilt();
    initRateCalculators();
    initMobileNav();
    initAnalysisModal();
    initScrollReveal();
    initActiveNavTracking();
});

/* ==========================================================================
   Appearance Preferences
   ========================================================================== */
function initThemeControls() {
    const root = document.documentElement;
    const toggle = document.getElementById('appearanceToggle');
    const icons = Array.from(document.querySelectorAll('[data-theme-icon]'));
    const storageKey = 'ipl-win-predictor-theme';
    const validThemes = ['light', 'dark', 'system'];
    const colorScheme = window.matchMedia
        ? window.matchMedia('(prefers-color-scheme: dark)')
        : null;
    let transitionTimer;

    if (!toggle || !icons.length) return;

    function nextTheme(mode, resolvedTheme) {
        const systemTheme = colorScheme && colorScheme.matches ? 'dark' : 'light';
        if (mode === 'system') return resolvedTheme === 'dark' ? 'light' : 'dark';
        return mode === systemTheme ? 'system' : systemTheme;
    }

    function applyTheme(mode, animate) {
        const resolvedTheme = mode === 'system'
            ? (colorScheme && colorScheme.matches ? 'dark' : 'light')
            : mode;

        if (animate) {
            root.classList.add('theme-transitioning');
            window.clearTimeout(transitionTimer);
            transitionTimer = window.setTimeout(() => {
                root.classList.remove('theme-transitioning');
            }, 280);
        }

        root.dataset.themeMode = mode;
        root.dataset.theme = resolvedTheme;
        root.dispatchEvent(new Event('themechange'));
        icons.forEach(icon => {
            if (icon.dataset.themeIcon === mode) {
                icon.removeAttribute('hidden');
            } else {
                icon.setAttribute('hidden', '');
            }
        });
        const nextMode = nextTheme(mode, resolvedTheme);
        const titleCase = value => value.charAt(0).toUpperCase() + value.slice(1);
        const currentLabel = titleCase(mode);
        const nextLabel = titleCase(nextMode);
        toggle.setAttribute(
            'aria-label',
            `Switch theme. Current theme: ${currentLabel}. Next theme: ${nextLabel}.`
        );
        toggle.title = `Theme: ${currentLabel} - click to switch to ${nextLabel}`;
    }

    function selectTheme(mode) {
        if (!validThemes.includes(mode)) return;
        applyTheme(mode, true);

        try {
            window.localStorage.setItem(storageKey, mode);
        } catch (error) {
            console.error('Theme preference could not be saved to localStorage.', error);
        }
    }

    const initialMode = validThemes.includes(root.dataset.themeMode)
        ? root.dataset.themeMode
        : 'system';
    applyTheme(initialMode, false);

    toggle.addEventListener('click', () => {
        selectTheme(nextTheme(root.dataset.themeMode, root.dataset.theme));
    });

    if (colorScheme) {
        const handleSystemThemeChange = () => {
            if (root.dataset.themeMode === 'system') applyTheme('system', true);
        };
        if (typeof colorScheme.addEventListener === 'function') {
            colorScheme.addEventListener('change', handleSystemThemeChange);
        } else if (typeof colorScheme.addListener === 'function') {
            colorScheme.addListener(handleSystemThemeChange);
        }
    }
}

/* ==========================================================================
   1. Interactive 3D Particle Cricket Sphere (Canvas)
   ========================================================================== */
function initHero3DCanvas() {
    const canvas = document.getElementById('hero3dCanvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    let animationFrameId;
    let width, height;
    let mouseX = 0, mouseY = 0;
    let targetRotX = 0.003, targetRotY = 0.005;
    let rotX = 0, rotY = 0;
    let accentCyan;
    let accentViolet;

    function updateThemeColors() {
        const styles = window.getComputedStyle(document.documentElement);
        accentCyan = styles.getPropertyValue('--accent-cyan').trim() || '#00D4FF';
        accentViolet = styles.getPropertyValue('--accent-violet').trim() || '#7C5CFF';
    }

    updateThemeColors();
    document.documentElement.addEventListener('themechange', updateThemeColors);

    // Resize canvas to match display container
    function resize() {
        const rect = canvas.getBoundingClientRect();
        width = canvas.width = rect.width * (window.devicePixelRatio || 1);
        height = canvas.height = rect.height * (window.devicePixelRatio || 1);
        ctx.scale(window.devicePixelRatio || 1, window.devicePixelRatio || 1);
    }
    resize();
    window.addEventListener('resize', resize);

    // Generate 3D points for a sphere and a distinctive cricket ball seam
    const numPoints = 260;
    const radius = 110;
    const points = [];

    // Sphere shell points
    for (let i = 0; i < numPoints; i++) {
        const phi = Math.acos(-1 + (2 * i) / numPoints);
        const theta = Math.sqrt(numPoints * Math.PI) * phi;
        points.push({
            x: radius * Math.cos(theta) * Math.sin(phi),
            y: radius * Math.sin(theta) * Math.sin(phi),
            z: radius * Math.cos(phi),
            isSeam: false
        });
    }

    // Cricket ball seam points (two intersecting curved stitches)
    const seamPoints = 90;
    for (let i = 0; i < seamPoints; i++) {
        const angle = (i / seamPoints) * Math.PI * 2;
        // Raised seam trajectory
        const seamRadius = radius + 2;
        const x = seamRadius * Math.cos(angle);
        const y = seamRadius * Math.sin(angle) * 0.95;
        const z = seamRadius * Math.sin(angle * 2) * 0.25;
        points.push({
            x: x,
            y: y,
            z: z,
            isSeam: true
        });
    }

    // Mouse movement tracking with damping
    window.addEventListener('mousemove', (e) => {
        const rect = canvas.getBoundingClientRect();
        if (e.clientX >= rect.left - 100 && e.clientX <= rect.right + 100 &&
            e.clientY >= rect.top - 100 && e.clientY <= rect.bottom + 100) {
            mouseX = (e.clientX - (rect.left + rect.width / 2)) * 0.0003;
            mouseY = (e.clientY - (rect.top + rect.height / 2)) * 0.0003;
        } else {
            mouseX = 0.003;
            mouseY = 0.005;
        }
    });

    let angleX = 0;
    let angleY = 0;

    function render() {
        const w = canvas.getBoundingClientRect().width;
        const h = canvas.getBoundingClientRect().height;

        ctx.clearRect(0, 0, w, h);

        targetRotX += (mouseY - targetRotX) * 0.05;
        targetRotY += (mouseX - targetRotY) * 0.05;

        angleX += targetRotX || 0.002;
        angleY += targetRotY || 0.004;

        const cosX = Math.cos(angleX);
        const sinX = Math.sin(angleX);
        const cosY = Math.cos(angleY);
        const sinY = Math.sin(angleY);

        const centerX = w / 2;
        const centerY = h / 2;
        const fov = 350;

        // Sort by Z for proper depth ordering
        const projected = [];

        for (let i = 0; i < points.length; i++) {
            const p = points[i];

            // Rotate around Y
            const x1 = p.x * cosY + p.z * sinY;
            const z1 = -p.x * sinY + p.z * cosY;

            // Rotate around X
            const y2 = p.y * cosX - z1 * sinX;
            const z2 = p.y * sinX + z1 * cosX;

            // 3D projection
            const scale = fov / (fov + z2 + radius);
            const x2d = centerX + x1 * scale;
            const y2d = centerY + y2 * scale;
            const alpha = Math.max(0.15, (z2 + radius) / (2 * radius));

            projected.push({
                x: x2d,
                y: y2d,
                z: z2,
                scale: scale,
                alpha: alpha,
                isSeam: p.isSeam
            });
        }

        projected.sort((a, b) => a.z - b.z);

        // Draw connecting seam lines
        ctx.beginPath();
        let firstSeam = true;
        for (let i = 0; i < projected.length; i++) {
            const pt = projected[i];
            if (pt.isSeam && pt.z > -radius * 0.4) {
                if (firstSeam) {
                    ctx.moveTo(pt.x, pt.y);
                    firstSeam = false;
                } else {
                    ctx.lineTo(pt.x, pt.y);
                }
            }
        }
        ctx.strokeStyle = accentViolet;
        ctx.globalAlpha = 0.25;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.globalAlpha = 1;

        // Draw particles
        for (let i = 0; i < projected.length; i++) {
            const pt = projected[i];
            const size = (pt.isSeam ? 2.5 : 1.8) * pt.scale;

            ctx.beginPath();
            ctx.arc(pt.x, pt.y, Math.max(0.8, size), 0, Math.PI * 2);

            if (pt.isSeam) {
                ctx.fillStyle = accentViolet;
                ctx.globalAlpha = pt.alpha;
                ctx.shadowColor = accentViolet;
                ctx.shadowBlur = 8;
            } else {
                ctx.fillStyle = accentCyan;
                ctx.globalAlpha = pt.alpha * 0.8;
                ctx.shadowColor = accentCyan;
                ctx.shadowBlur = 4;
            }

            ctx.fill();
            ctx.globalAlpha = 1;
        }
        ctx.shadowBlur = 0;

        animationFrameId = requestAnimationFrame(render);
    }

    render();
}

/* ==========================================================================
   2. 3D Perspective Card Tilt
   ========================================================================== */
function init3DCardTilt() {
    const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const tiltCards = document.querySelectorAll('.tilt-card');
    if (prefersReducedMotion || !tiltCards.length || window.innerWidth < 992) return;

    tiltCards.forEach(card => {
        card.addEventListener('mousemove', (e) => {
            const rect = card.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;

            const centerX = rect.width / 2;
            const centerY = rect.height / 2;

            const rotateX = ((y - centerY) / centerY) * -4;
            const rotateY = ((x - centerX) / centerX) * 4;

            card.style.transform = `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) scale3d(1.01, 1.01, 1.01)`;
        });

        card.addEventListener('mouseleave', () => {
            card.style.transform = 'perspective(1000px) rotateX(0deg) rotateY(0deg) scale3d(1, 1, 1)';
        });
    });
}

/* ==========================================================================
   3. Floating Prediction Analysis Dashboard (Modal Engine)
   ========================================================================== */
function initAnalysisModal() {
    const modalBackdrop = document.getElementById('analysisModalBackdrop');
    const modalDialog = document.getElementById('analysisModalDialog');
    const closeBtn = document.getElementById('modalCloseBtn');
    const editBtn = document.getElementById('modalEditBtn');
    const resetBtn = document.getElementById('modalResetBtn');
    const downloadBtn = document.getElementById('modalDownloadBtn');
    const form = document.getElementById('predictForm');
    const submitBtn = document.getElementById('submitBtn');
    const btnText = document.getElementById('btnText');
    const spinner = document.getElementById('btnSpinner');
    const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    // Current active prediction data cache for report download
    let currentPrediction = null;
    let gaugeTimeoutId = null;
    let gaugeRafId = null;
    let donutTimeoutId = null;

    function closeModal() {
        if (!modalBackdrop) return;
        modalBackdrop.classList.remove('active');
        document.body.style.overflow = '';
    }

    function openModal() {
        if (!modalBackdrop) return;
        if (modalDialog) modalDialog.scrollTop = 0;
        modalBackdrop.classList.add('active');
        document.body.style.overflow = 'hidden';
    }

    // Animate circular gauge
    function animateGauge(winProbability, isWin) {
        const ring = document.getElementById('modalGaugeRing');
        const valueDisplay = document.getElementById('modalGaugeVal');
        if (!ring || !valueDisplay) return;

        const targetProb = parseFloat(winProbability);
        if (!Number.isFinite(targetProb)) return;
        const clampedProb = Math.max(0, Math.min(100, targetProb));

        if (gaugeTimeoutId) clearTimeout(gaugeTimeoutId);
        if (gaugeRafId) cancelAnimationFrame(gaugeRafId);

        const attrRadius = parseFloat(ring.getAttribute('r'));
        const radius = Number.isFinite(attrRadius) && attrRadius > 0
            ? attrRadius
            : ((ring.r && ring.r.baseVal && ring.r.baseVal.value) || 82);
        const circumference = 2 * Math.PI * radius;
        const targetOffset = circumference - (clampedProb / 100) * circumference;

        ring.setAttribute('data-probability', clampedProb.toFixed(2));
        ring.setAttribute('data-predicted-class', isWin ? '1' : '0');

        if (isWin) {
            ring.classList.add('win-ring');
            ring.classList.remove('loss-ring');
        } else {
            ring.classList.add('loss-ring');
            ring.classList.remove('win-ring');
        }

        if (prefersReducedMotion) {
            ring.style.transition = 'none';
            ring.style.strokeDasharray = `${circumference} ${circumference}`;
            ring.style.strokeDashoffset = `${targetOffset}`;
            valueDisplay.textContent = clampedProb.toFixed(2);
            return;
        }

        // Reset immediately without transition before starting new sweep
        ring.style.transition = 'none';
        ring.style.strokeDasharray = `${circumference} ${circumference}`;
        ring.style.strokeDashoffset = `${circumference}`;
        ring.getBoundingClientRect();

        gaugeTimeoutId = setTimeout(() => {
            ring.style.transition = 'stroke-dashoffset 1.3s cubic-bezier(0.2, 0.8, 0.2, 1)';
            ring.style.strokeDashoffset = `${targetOffset}`;
        }, 80);

        // Value count-up animation synced to gauge sweep
        const duration = 1200;
        const startTime = performance.now();
        valueDisplay.textContent = '0.00';

        function updateCounter(currentTime) {
            const elapsed = Math.max(0, currentTime - startTime);
            const progress = Math.min(elapsed / duration, 1);
            const ease = 1 - Math.pow(1 - progress, 3);
            valueDisplay.textContent = (clampedProb * ease).toFixed(2);

            if (progress < 1) {
                gaugeRafId = requestAnimationFrame(updateCounter);
            } else {
                valueDisplay.textContent = clampedProb.toFixed(2);
                gaugeRafId = null;
            }
        }
        gaugeRafId = requestAnimationFrame(updateCounter);
    }

    // Animate donut chart
    function animateDonut(winProbability) {
        const winSegment = document.getElementById('donutWinSegment');
        const centerVal = document.getElementById('donutCenterVal');
        if (!winSegment) return;

        const targetProb = parseFloat(winProbability);
        if (!Number.isFinite(targetProb)) return;
        const clampedProb = Math.max(0, Math.min(100, targetProb));

        if (donutTimeoutId) clearTimeout(donutTimeoutId);

        const attrRadius = parseFloat(winSegment.getAttribute('r'));
        const radius = Number.isFinite(attrRadius) && attrRadius > 0 ? attrRadius : 60;
        const circumference = 2 * Math.PI * radius;
        const winOffset = circumference - (circumference * (clampedProb / 100));

        if (prefersReducedMotion) {
            winSegment.style.transition = 'none';
            winSegment.style.strokeDasharray = `${circumference}`;
            winSegment.style.strokeDashoffset = `${winOffset}`;
            if (centerVal) centerVal.textContent = `${clampedProb.toFixed(2)}%`;
            return;
        }

        winSegment.style.transition = 'none';
        winSegment.style.strokeDasharray = `${circumference}`;
        winSegment.style.strokeDashoffset = `${circumference}`;
        winSegment.getBoundingClientRect();

        donutTimeoutId = setTimeout(() => {
            winSegment.style.transition = 'stroke-dashoffset 1.2s cubic-bezier(0.2, 0.8, 0.2, 1)';
            winSegment.style.strokeDashoffset = `${winOffset}`;
        }, 100);

        if (centerVal) {
            centerVal.textContent = `${clampedProb.toFixed(2)}%`;
        }
    }

    // Update modal DOM with prediction payload
    function updateModalData(pred) {
        currentPrediction = pred;
        const isWin = pred.predicted_class === 1;

        // Header metadata
        const battingEl = document.getElementById('modalBattingTeam');
        const bowlingEl = document.getElementById('modalBowlingTeam');
        const venueEl = document.getElementById('modalVenue');
        if (battingEl) battingEl.textContent = pred.batting_team;
        if (bowlingEl) bowlingEl.textContent = pred.bowling_team;
        if (venueEl) venueEl.textContent = `Venue: ${pred.match_summary.city}`;

        // Winner hero
        const winnerNameEl = document.getElementById('modalWinnerName');
        const outcomeBadgeEl = document.getElementById('modalOutcomeBadge');
        if (winnerNameEl) {
            winnerNameEl.textContent = pred.predicted_winner;
            winnerNameEl.className = `winner-display-name ${isWin ? 'text-win' : 'text-loss'}`;
        }
        if (outcomeBadgeEl) {
            outcomeBadgeEl.textContent = isWin ? 'BATTING TEAM FAVOURED' : 'BOWLING TEAM FAVOURED';
            outcomeBadgeEl.className = `outcome-badge-pill ${isWin ? 'badge-win' : 'badge-loss'}`;
        }

        // Narrative
        const narrBatting = document.getElementById('modalNarrativeBatting');
        const narrBowling = document.getElementById('modalNarrativeBowling');
        const narrWinProb = document.getElementById('modalNarrativeWinProb');
        const narrTarget = document.getElementById('modalNarrativeTarget');
        if (narrBatting) narrBatting.textContent = pred.batting_team;
        if (narrBowling) narrBowling.textContent = pred.bowling_team;
        if (narrWinProb) narrWinProb.textContent = `${pred.win_probability.toFixed(2)}%`;
        if (narrTarget) narrTarget.textContent = pred.match_summary.target_runs;

        // Split meter
        const splitBatting = document.getElementById('modalSplitBattingTeam');
        const splitBowling = document.getElementById('modalSplitBowlingTeam');
        const splitWinProb = document.getElementById('modalSplitWinProb');
        const splitLossProb = document.getElementById('modalSplitLossProb');
        const splitWinBar = document.getElementById('modalSplitWinBar');
        const splitLossBar = document.getElementById('modalSplitLossBar');

        if (splitBatting) splitBatting.textContent = pred.batting_team;
        if (splitBowling) splitBowling.textContent = pred.bowling_team;
        if (splitWinProb) splitWinProb.textContent = `${pred.win_probability.toFixed(2)}%`;
        if (splitLossProb) splitLossProb.textContent = `${pred.loss_probability.toFixed(2)}%`;
        if (splitWinBar) splitWinBar.style.width = `${pred.win_probability}%`;
        if (splitLossBar) splitLossBar.style.width = `${pred.loss_probability}%`;

        // Equity overview cards
        const eqWin = document.getElementById('modalEquityWin');
        const eqLoss = document.getElementById('modalEquityLoss');
        const eqPressure = document.getElementById('modalEquityPressure');
        if (eqWin) eqWin.textContent = `${pred.win_probability.toFixed(2)}%`;
        if (eqLoss) eqLoss.textContent = `${pred.loss_probability.toFixed(2)}%`;
        if (eqPressure) eqPressure.textContent = pred.match_summary.chase_pressure;

        // Donut legend
        const legBatting = document.getElementById('legendBattingTeam');
        const legBowling = document.getElementById('legendBowlingTeam');
        const legWin = document.getElementById('legendWinVal');
        const legLoss = document.getElementById('legendLossVal');
        if (legBatting) legBatting.textContent = pred.batting_team;
        if (legBowling) legBowling.textContent = pred.bowling_team;
        if (legWin) legWin.textContent = `${pred.win_probability.toFixed(2)}%`;
        if (legLoss) legLoss.textContent = `${pred.loss_probability.toFixed(2)}%`;

        // Run rate comparison
        const crrText = document.getElementById('crrValText');
        const rrrText = document.getElementById('rrrValText');
        const crrBar = document.getElementById('crrBarFill');
        const rrrBar = document.getElementById('rrrBarFill');
        const rateDeltaChip = document.getElementById('rateDeltaChip');
        const rateStatusNote = document.getElementById('rateStatusNote');

        if (crrText) crrText.textContent = pred.match_summary.cur_run_rate.toFixed(2);
        if (rrrText) rrrText.textContent = pred.match_summary.req_run_rate.toFixed(2);
        const maxRateScale = Math.max(20, pred.match_summary.cur_run_rate, pred.match_summary.req_run_rate);
        if (crrBar) crrBar.style.width = `${Math.min(100, (pred.match_summary.cur_run_rate / maxRateScale) * 100)}%`;
        if (rrrBar) rrrBar.style.width = `${Math.min(100, (pred.match_summary.req_run_rate / maxRateScale) * 100)}%`;

        const delta = pred.match_summary.rate_delta;
        if (rateDeltaChip) {
            rateDeltaChip.textContent = `Δ ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} rpo`;
        }
        if (rateStatusNote) {
            rateStatusNote.innerHTML = delta >= 0
                ? '<span class="status-indicator-dot dot-green"></span> Current scoring velocity exceeds required chase tempo.'
                : '<span class="status-indicator-dot dot-amber"></span> Chasing team needs to score at a higher velocity than current pace.';
        }

        // Chase Pressure
        const pressureBadge = document.getElementById('modalPressureBadge');
        const pressureDesc = document.getElementById('modalPressureDesc');
        const runsPerBallEl = document.getElementById('modalRunsPerBall');
        const oversRemainingEl = document.getElementById('modalOversRemaining');

        if (pressureBadge) {
            pressureBadge.textContent = `${pred.match_summary.chase_pressure} PRESSURE`;
            pressureBadge.className = `pressure-badge-pill ${pred.match_summary.pressure_color}`;
        }
        if (pressureDesc) pressureDesc.textContent = pred.match_summary.pressure_desc;
        if (runsPerBallEl) runsPerBallEl.textContent = pred.match_summary.runs_per_ball.toFixed(2);
        if (oversRemainingEl) oversRemainingEl.textContent = pred.match_summary.overs_left.toFixed(1);

        // Resource meters
        const rwText = document.getElementById('resourceWicketsText');
        const rwFill = document.getElementById('resourceWicketsFill');
        const rwSub = document.getElementById('resourceWicketsSub');
        if (rwText) rwText.textContent = `${pred.match_summary.wickets} / 10`;
        if (rwFill) rwFill.style.width = `${pred.match_summary.wickets * 10}%`;
        if (rwSub) rwSub.textContent = `${10 - pred.match_summary.wickets} wickets lost so far`;

        const rbText = document.getElementById('resourceBallsText');
        const rbFill = document.getElementById('resourceBallsFill');
        const rbSub = document.getElementById('resourceBallsSub');
        if (rbText) rbText.textContent = `${pred.match_summary.balls_left} / 120 balls`;
        if (rbFill) rbFill.style.width = `${(pred.match_summary.balls_left / 120) * 100}%`;
        if (rbSub) rbSub.textContent = `${pred.match_summary.overs_left.toFixed(1)} overs left in innings`;

        const rsText = document.getElementById('resourceScoreText');
        const rsFill = document.getElementById('resourceScoreFill');
        const rsSub = document.getElementById('resourceScoreSub');
        if (rsText) rsText.textContent = `${pred.match_summary.current_score} / ${pred.match_summary.target_runs} runs`;
        if (rsFill) rsFill.style.width = `${Math.min(100, (pred.match_summary.current_score / pred.match_summary.target_runs) * 100)}%`;
        if (rsSub) rsSub.textContent = `${pred.match_summary.runs_left} runs remaining to win`;

        // Situation Chips
        const chipTarget = document.getElementById('chipTargetRuns');
        const chipRuns = document.getElementById('chipRunsLeft');
        const chipBalls = document.getElementById('chipBallsLeft');
        const chipWickets = document.getElementById('chipWickets');
        const chipCur = document.getElementById('chipCurRate');
        const chipReq = document.getElementById('chipReqRate');

        if (chipTarget) chipTarget.textContent = pred.match_summary.target_runs;
        if (chipRuns) chipRuns.textContent = pred.match_summary.runs_left;
        if (chipBalls) chipBalls.innerHTML = `${pred.match_summary.balls_left} <small class="chip-sub">(${pred.match_summary.overs_left.toFixed(1)} ov)</small>`;
        if (chipWickets) chipWickets.innerHTML = `${pred.match_summary.wickets} <small class="chip-sub">/ 10</small>`;
        if (chipCur) chipCur.textContent = pred.match_summary.cur_run_rate.toFixed(2);
        if (chipReq) chipReq.textContent = pred.match_summary.req_run_rate.toFixed(2);

        // AI Insights List
        const insightsContainer = document.getElementById('modalInsightsContainer');
        if (insightsContainer && pred.match_summary.insights) {
            insightsContainer.innerHTML = '';
            pred.match_summary.insights.forEach(insight => {
                const item = document.createElement('div');
                item.className = 'ai-insight-item';
                item.innerHTML = `<span class="insight-bullet">⚡</span><span class="insight-text">${insight}</span>`;
                insightsContainer.appendChild(item);
            });
        }

        // Trigger animations
        animateGauge(pred.win_probability, isWin);
        animateDonut(pred.win_probability);
    }

    // Report download handler
    function downloadReport() {
        const p = currentPrediction || {
            batting_team: document.getElementById('modalBattingTeam')?.textContent || 'Chasing Team',
            bowling_team: document.getElementById('modalBowlingTeam')?.textContent || 'Defending Team',
            win_probability: parseFloat(document.getElementById('modalGaugeVal')?.textContent || '88.66'),
            loss_probability: parseFloat(document.getElementById('modalSplitLossProb')?.textContent || '11.34'),
            predicted_winner: document.getElementById('modalWinnerName')?.textContent || 'Winner',
            match_summary: {
                city: document.getElementById('modalVenue')?.textContent.replace('Venue: ', '') || 'Bengaluru',
                target_runs: document.getElementById('chipTargetRuns')?.textContent || '185',
                runs_left: document.getElementById('chipRunsLeft')?.textContent || '38',
                balls_left: document.getElementById('chipBallsLeft')?.textContent || '24',
                wickets: document.getElementById('chipWickets')?.textContent || '6',
                cur_run_rate: document.getElementById('chipCurRate')?.textContent || '9.19',
                req_run_rate: document.getElementById('chipReqRate')?.textContent || '9.50',
                chase_pressure: document.getElementById('modalEquityPressure')?.textContent || 'MODERATE'
            }
        };

        const timestamp = new Date().toLocaleString();
        const reportContent = `================================================================================
IPL SECOND-INNINGS RUN CHASE OUTCOME ANALYSIS REPORT
AI-Powered Sports Analytics Engine (XGBoost Pipeline)
Generated on: ${timestamp}
================================================================================

1. MATCH CONTEXT & SCENARIO
--------------------------------------------------------------------------------
Chasing Team (Batting) : ${p.batting_team}
Defending Team (Bowling): ${p.bowling_team}
Venue City             : ${p.match_summary.city}
Target Total           : ${p.match_summary.target_runs} runs
Runs Required          : ${p.match_summary.runs_left} runs
Balls Remaining        : ${p.match_summary.balls_left} deliveries
Wickets Remaining      : ${p.match_summary.wickets} in hand
Current Run Rate (CRR) : ${p.match_summary.cur_run_rate} rpo
Required Run Rate (RRR): ${p.match_summary.req_run_rate} rpo
Chase Pressure Rating  : ${p.match_summary.chase_pressure}

2. MODEL PREDICTION & WIN/LOSS PROBABILITY
--------------------------------------------------------------------------------
Projected Winner       : ${p.predicted_winner}
Batting Win Probability: ${p.win_probability}%
Bowling Win Probability: ${p.loss_probability}%

3. HELD-OUT TEST BENCHMARK SPECIFICATIONS
--------------------------------------------------------------------------------
Classifier Architecture: Scikit-learn Pipeline (ColumnTransformer + XGBoost)
Test Sample Count      : 14,233 ball-by-ball deliveries
Test Accuracy          : 97.55% (13,884 / 14,233 correct)
Test ROC-AUC           : 99.75%
Test Precision         : 97.07%
Test Recall            : 98.30%
Test F1-Score          : 97.68%
Cross-Validation Mean  : 0.99948 ROC-AUC (5-Fold Stratified CV)
Best Hyperparameters   : n_estimators = 200, max_depth = 5

4. ACADEMIC LIMITATION DISCLAIMER
--------------------------------------------------------------------------------
The underlying dataset lacks an explicit match_id column. Stratified 
cross-validation was performed at the delivery level. Predictions reflect
model estimates based on instantaneous run chase parameters and are not
guaranteed live match outcomes.

================================================================================
IPL Win Predictor • Final Year B.Tech CSE Data Science & Data Engineering Project
================================================================================`;

        const blob = new Blob([reportContent], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `IPL_Chase_Analysis_${p.batting_team.replace(/\s+/g, '_')}_vs_${p.bowling_team.replace(/\s+/g, '_')}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    // Form submission interception
    if (form) {
        form.addEventListener('submit', async (e) => {
            e.preventDefault();

            if (!form.checkValidity()) {
                form.reportValidity();
                return;
            }

            if (submitBtn) submitBtn.disabled = true;
            if (btnText) btnText.textContent = 'ANALYZING MATCH OUTCOME...';
            if (spinner) spinner.style.display = 'inline-block';

            try {
                const formData = new FormData(form);
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData,
                    headers: {
                        'X-Requested-With': 'XMLHttpRequest',
                        'Accept': 'application/json'
                    }
                });

                const data = await response.json();
                if (response.ok && data.status === 'success') {
                    openModal();
                    updateModalData(data.prediction);
                } else {
                    alert(data.message || 'Error generating match prediction. Please review inputs.');
                }
            } catch (err) {
                console.error('Fetch error during prediction:', err);
                // Fallback to standard form submission if AJAX fails
                form.submit();
            } finally {
                if (submitBtn) submitBtn.disabled = false;
                if (btnText) btnText.textContent = 'ANALYZE MATCH OUTCOME';
                if (spinner) spinner.style.display = 'none';
            }
        });
    }

    // Modal Control Event Listeners
    if (closeBtn) closeBtn.addEventListener('click', closeModal);

    if (modalBackdrop) {
        modalBackdrop.addEventListener('click', (e) => {
            if (e.target === modalBackdrop) closeModal();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modalBackdrop && modalBackdrop.classList.contains('active')) {
            closeModal();
        }
    });

    if (editBtn) {
        editBtn.addEventListener('click', () => {
            closeModal();
            const predictorSec = document.getElementById('predictor');
            if (predictorSec) predictorSec.scrollIntoView({ behavior: 'smooth' });
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            if (form) form.reset();
            closeModal();
            const predictorSec = document.getElementById('predictor');
            if (predictorSec) predictorSec.scrollIntoView({ behavior: 'smooth' });
        });
    }

    if (downloadBtn) downloadBtn.addEventListener('click', downloadReport);

    // Apply data-initial-width attributes on page load (clamped 0-100%)
    document.querySelectorAll('[data-initial-width]').forEach(el => {
        const raw = parseFloat(el.getAttribute('data-initial-width'));
        if (Number.isFinite(raw)) {
            el.style.width = `${Math.max(0, Math.min(100, raw))}%`;
        }
    });

    // Initial check: if modal is already active via server template rendering (e.g. standard POST / refresh)
    if (modalBackdrop && modalBackdrop.classList.contains('active')) {
        document.body.style.overflow = 'hidden';
        const ring = document.getElementById('modalGaugeRing');
        const rawProb = ring ? ring.getAttribute('data-probability') : null;
        const parsedProb = rawProb !== null && rawProb !== '' ? parseFloat(rawProb) : NaN;
        const predClass = ring ? ring.getAttribute('data-predicted-class') : null;
        if (Number.isFinite(parsedProb)) {
            const isWin = predClass !== null ? predClass === '1' : parsedProb >= 50;
            animateGauge(parsedProb, isWin);
            animateDonut(parsedProb);
        }
    }
}

/* ==========================================================================
   4. Scoring Rates & Quick Preset Helpers
   ========================================================================== */
function initRateCalculators() {
    const autoCalcBtn = document.getElementById('autoCalcBtn');
    const sampleBtn = document.getElementById('sampleDataBtn');

    if (autoCalcBtn) {
        autoCalcBtn.addEventListener('click', () => {
            const target = parseFloat(document.getElementById('target_runs').value);
            const runsLeft = parseFloat(document.getElementById('runs_left').value);
            const ballsLeft = parseFloat(document.getElementById('balls_left').value);

            if (!isNaN(runsLeft) && !isNaN(ballsLeft) && ballsLeft > 0) {
                const rrr = (runsLeft * 6) / ballsLeft;
                const rrrField = document.getElementById('req_run_rate');
                if (rrrField) rrrField.value = rrr.toFixed(2);
            }

            if (!isNaN(target) && !isNaN(runsLeft) && !isNaN(ballsLeft)) {
                const ballsBowled = 120 - ballsLeft;
                const runsScored = target - runsLeft;
                if (ballsBowled > 0 && runsScored >= 0) {
                    const crr = (runsScored * 6) / ballsBowled;
                    const crrField = document.getElementById('cur_run_rate');
                    if (crrField) crrField.value = crr.toFixed(2);
                }
            }

            // Provide visual feedback
            autoCalcBtn.classList.add('calc-active');
            setTimeout(() => autoCalcBtn.classList.remove('calc-active'), 600);
        });
    }

    if (sampleBtn) {
        sampleBtn.addEventListener('click', () => {
            const battingTeam = document.getElementById('batting_team');
            const bowlingTeam = document.getElementById('bowling_team');
            const city = document.getElementById('city');
            const targetRuns = document.getElementById('target_runs');
            const runsLeft = document.getElementById('runs_left');
            const ballsLeft = document.getElementById('balls_left');
            const wickets = document.getElementById('wickets');
            const curRunRate = document.getElementById('cur_run_rate');
            const reqRunRate = document.getElementById('req_run_rate');

            if (battingTeam) battingTeam.value = 'Royal Challengers Bangalore';
            if (bowlingTeam) bowlingTeam.value = 'Chennai Super Kings';
            if (city) city.value = 'Bengaluru';
            if (targetRuns) targetRuns.value = '185';
            if (runsLeft) runsLeft.value = '38';
            if (ballsLeft) ballsLeft.value = '24';
            if (wickets) wickets.value = '6';
            if (curRunRate) curRunRate.value = '9.19';
            if (reqRunRate) reqRunRate.value = '9.50';

            // Highlight filled fields briefly
            const inputs = document.querySelectorAll('#predictForm input, #predictForm select');
            inputs.forEach(input => {
                input.classList.add('field-autofill');
                setTimeout(() => input.classList.remove('field-autofill'), 800);
            });
        });
    }
}

/* ==========================================================================
   5. Mobile Navigation
   ========================================================================== */
function initMobileNav() {
    const toggle = document.getElementById('mobileNavToggle');
    const menu = document.getElementById('mobileNavMenu');

    if (toggle && menu) {
        toggle.addEventListener('click', () => {
            menu.classList.toggle('nav-open');
            toggle.setAttribute('aria-expanded', menu.classList.contains('nav-open'));
        });

        // Close when clicking nav links
        menu.querySelectorAll('a').forEach(link => {
            link.addEventListener('click', () => {
                menu.classList.remove('nav-open');
                toggle.setAttribute('aria-expanded', false);
            });
        });
    }
}

/* ==========================================================================
   6. Scroll Reveal & Benchmark Entrance Animations
   ========================================================================== */
function initScrollReveal() {
    const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const sections = document.querySelectorAll('.reveal-section');
    if (prefersReducedMotion || !sections.length || !('IntersectionObserver' in window)) {
        sections.forEach(sec => sec.classList.add('is-visible'));
        return;
    }

    document.body.classList.add('reveal-enabled');

    const observer = new IntersectionObserver((entries, obs) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('is-visible');
                obs.unobserve(entry.target);
            }
        });
    }, {
        threshold: 0.08,
        rootMargin: '0px 0px -40px 0px'
    });

    sections.forEach(sec => observer.observe(sec));
}

/* ==========================================================================
   7. Active Navigation Link Tracking (Scroll Spy)
   ========================================================================== */
function initActiveNavTracking() {
    const navLinks = document.querySelectorAll('.nav-menu .nav-link');
    if (!navLinks.length) return;

    const sectionMap = [];
    navLinks.forEach(link => {
        const targetId = link.getAttribute('href');
        if (targetId && targetId.startsWith('#')) {
            const targetEl = document.querySelector(targetId);
            if (targetEl) sectionMap.push({ id: targetId, link, el: targetEl });
        }
    });

    if (!sectionMap.length) return;

    function updateActiveLink() {
        const scrollPos = window.scrollY + 140;
        let current = sectionMap[0];

        for (let i = 0; i < sectionMap.length; i++) {
            const item = sectionMap[i];
            if (item.el.offsetTop <= scrollPos) {
                current = item;
            }
        }

        navLinks.forEach(l => l.classList.remove('active'));
        if (current) current.link.classList.add('active');
    }

    window.addEventListener('scroll', updateActiveLink, { passive: true });
    updateActiveLink();
}

/* ==========================================================================
   8. Cinematic Opening Letter-Grid Reveal Intro
   ========================================================================== */
function initIntroAnimation() {
    const overlay = document.getElementById('introOverlay');
    const gridEl = document.getElementById('introLetterGrid');
    const taglineWrap = document.getElementById('introTaglineWrap');
    const skipBtn = document.getElementById('introSkipBtn');

    if (!overlay || !gridEl) {
        document.documentElement.classList.remove('intro-active');
        return;
    }

    const prefersReducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const isCompact = window.innerWidth < 768;
    const cols = isCompact ? 11 : 19;
    const rows = isCompact ? 11 : 9;
    const glyphs = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+%#Δ•';

    gridEl.style.setProperty('--intro-cols', String(cols));

    // Exact existing brand title laid out cleanly within the matrix
    const targetLines = isCompact
        ? [{ row: 4, text: 'IPL WIN' }, { row: 6, text: 'PREDICTOR' }]
        : [{ row: 4, text: 'IPL WIN PREDICTOR' }];

    const targetMap = new Map();
    let orderIdx = 0;
    const totalTargetChars = targetLines.reduce((acc, item) => acc + item.text.length, 0);

    targetLines.forEach(({ row, text }) => {
        const startCol = Math.floor((cols - text.length) / 2);
        for (let i = 0; i < text.length; i++) {
            const col = startCol + i;
            const key = `${row}:${col}`;
            // Lock letters smoothly between 850ms and 2450ms
            const progress = totalTargetChars > 1 ? orderIdx / (totalTargetChars - 1) : 0;
            const jitter = ((i * 37) % 140) - 70;
            const lockAt = 850 + progress * 1500 + jitter;
            targetMap.set(key, {
                char: text[i],
                isSpace: text[i] === ' ',
                lockAt: Math.max(750, Math.min(2480, lockAt))
            });
            orderIdx++;
        }
    });

    const centerCol = (cols - 1) / 2;
    const centerRow = (rows - 1) / 2;
    const maxDist = Math.hypot(centerCol, centerRow) || 1;

    const fragment = document.createDocumentFragment();
    const cells = [];

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const el = document.createElement('span');
            el.className = 'intro-cell';

            const distNorm = Math.hypot(c - centerCol, r - centerRow) / maxDist;
            const enterDelay = Math.round(distNorm * 280);
            const exitDelay = Math.round(distNorm * 260);
            el.style.setProperty('--cell-enter-delay', `${enterDelay}ms`);
            el.style.setProperty('--cell-exit-delay', `${exitDelay}ms`);

            const targetInfo = targetMap.get(`${r}:${c}`);
            const isTarget = Boolean(targetInfo);

            if (isTarget) {
                el.classList.add('is-target');
                if (targetInfo.isSpace) {
                    el.classList.add('is-space');
                    el.textContent = '';
                } else {
                    el.textContent = prefersReducedMotion
                        ? targetInfo.char
                        : glyphs[Math.floor(Math.random() * glyphs.length)];
                }
            } else {
                if ((r * cols + c) % 7 === 0) {
                    el.classList.add('is-glint');
                }
                el.textContent = prefersReducedMotion && (r + c) % 2 === 0
                    ? '•'
                    : glyphs[Math.floor(Math.random() * glyphs.length)];
            }

            fragment.appendChild(el);
            cells.push({
                el,
                isTarget,
                isSpace: targetInfo ? targetInfo.isSpace : false,
                targetChar: targetInfo ? targetInfo.char : '',
                lockAt: targetInfo ? targetInfo.lockAt : Infinity,
                locked: false
            });
        }
    }

    gridEl.appendChild(fragment);

    let finished = false;
    let rafId = null;
    const timers = [];

    function scheduleTimer(fn, delay) {
        const id = setTimeout(fn, delay);
        timers.push(id);
        return id;
    }

    function cleanupOverlay() {
        document.documentElement.classList.remove('intro-active');
        overlay.setAttribute('aria-hidden', 'true');
        if (overlay.parentNode) {
            overlay.parentNode.removeChild(overlay);
        }
    }

    function finishIntro(immediate) {
        if (finished) return;
        finished = true;

        if (rafId) cancelAnimationFrame(rafId);
        timers.forEach(clearTimeout);
        document.removeEventListener('keydown', onIntroKeyDown);

        if (immediate) {
            overlay.classList.add('is-dissolving');
            overlay.classList.add('is-exiting');
            setTimeout(cleanupOverlay, 480);
            return;
        }

        overlay.classList.add('is-dissolving');
        scheduleTimer(() => {
            overlay.classList.add('is-exiting');
        }, 240);
        scheduleTimer(cleanupOverlay, 900);
    }

    function onIntroKeyDown(e) {
        if (e.key === 'Escape') {
            finishIntro(true);
        }
    }

    if (skipBtn) {
        skipBtn.addEventListener('click', () => finishIntro(true));
    }
    document.addEventListener('keydown', onIntroKeyDown);

    // Failsafe to ensure page is always interactive even if backgrounded
    scheduleTimer(() => {
        if (!finished) finishIntro(true);
    }, 5000);

    // Accessible reduced-motion path: crisp static brand lock -> gentle fade
    if (prefersReducedMotion) {
        cells.forEach(cell => {
            cell.el.classList.add('is-visible');
            if (cell.isTarget && !cell.isSpace) {
                cell.el.textContent = cell.targetChar;
                cell.el.classList.add('is-locked');
            }
        });
        overlay.classList.add('is-calming');
        if (taglineWrap) taglineWrap.classList.add('is-visible');
        scheduleTimer(() => {
            overlay.classList.add('is-exiting');
            scheduleTimer(cleanupOverlay, 300);
        }, 650);
        return;
    }

    // Phase 1 (0 - 0.5s): Staggered reveal of random letter grid
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            cells.forEach(cell => cell.el.classList.add('is-visible'));
        });
    });

    // Phase 2 & 3 (0.5s - 3.0s): Controlled shuffle + intelligent target lock-in
    const startTime = performance.now();
    let lastShuffleTime = startTime;
    let calmed = false;

    function tick(now) {
        if (finished) return;
        const elapsed = Math.max(0, now - startTime);

        // Lock target letters when their staggered timestamp arrives
        for (let i = 0; i < cells.length; i++) {
            const cell = cells[i];
            if (cell.isTarget && !cell.locked && elapsed >= cell.lockAt) {
                cell.locked = true;
                if (!cell.isSpace) {
                    cell.el.textContent = cell.targetChar;
                }
                cell.el.classList.add('is-locked');
            }
        }

        // Throttle random character shuffling (~75ms) to keep CPU low
        if (elapsed < 2920 && now - lastShuffleTime >= 75) {
            lastShuffleTime = now;
            for (let i = 0; i < cells.length; i++) {
                const cell = cells[i];
                if (cell.locked || cell.isSpace) continue;

                // Calm background shuffle rate once the brand name is nearly complete
                const chance = elapsed > 2450 ? 0.08 : (cell.isTarget ? 0.85 : 0.28);
                if (Math.random() < chance) {
                    cell.el.textContent = glyphs[Math.floor(Math.random() * glyphs.length)];
                }
            }
        }

        // Phase 3 (2.48s - 3.02s): Dim matrix background and reveal tagline sharply
        if (!calmed && elapsed >= 2480) {
            calmed = true;
            overlay.classList.add('is-calming');
            if (taglineWrap) taglineWrap.classList.add('is-visible');
        }

        // Phase 4 (3.02s - 3.7s): Seamless grid dissolve + overlay transition into homepage
        if (elapsed >= 3020) {
            finishIntro(false);
            return;
        }

        rafId = requestAnimationFrame(tick);
    }

    rafId = requestAnimationFrame(tick);
}

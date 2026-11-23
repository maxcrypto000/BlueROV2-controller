import os
import json
import pandas as pd

base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, 'eval_trajectory.csv')
if not os.path.exists(csv_path):
    csv_path = 'eval_trajectory.csv'

df = pd.read_csv(csv_path)
data_json = df.to_json(orient='records')
if 'target_x' in df.columns:
    target_coord = [float(df['target_x'].iloc[0]), float(df['target_y'].iloc[0]), float(df['target_z'].iloc[0])]
else:
    target_coord = [3.5, 1.5, -1.5]

obstacles_list = []
for i in range(1, 7):
    if f'obs{i}_x' in df.columns:
        oz = float(df[f'obs{i}_z'].iloc[0])
        if oz > -50.0:  # Include only active pillars, skip hidden ones at z=-100m
            obstacles_list.append([
                float(df[f'obs{i}_x'].iloc[0]),
                float(df[f'obs{i}_y'].iloc[0]),
                oz,
            ])
if not obstacles_list and 'obs_x' in df.columns:
    obstacles_list.append([float(df['obs_x'].iloc[0]), float(df['obs_y'].iloc[0]), float(df['obs_z'].iloc[0])])
if not obstacles_list:
    obstacles_list = [[1.8, 0.7, -2.0]]
obs_coord = obstacles_list[0]

html_template = """<!DOCTYPE html>
<html lang="it">
<head>
    <meta charset="UTF-8">
    <title>BlueROV2 - Simulatore Volo 3D</title>
    <style>
        body { margin: 0; overflow: hidden; background-color: #05101a; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; color: #fff; }
        #canvas3d { width: 100vw; height: 100vh; display: block; }
        #hud {
            position: absolute; top: 15px; left: 15px; background: rgba(10, 25, 40, 0.85);
            padding: 15px 20px; border-radius: 8px; border: 1px solid #1e5782;
            box-shadow: 0 4px 15px rgba(0,0,0,0.5); pointer-events: none; min-width: 260px;
        }
        #hud h2 { margin: 0 0 10px 0; font-size: 16px; color: #00d2ff; text-transform: uppercase; letter-spacing: 1px; }
        .hud-row { display: flex; justify-content: space-between; margin: 4px 0; font-size: 13px; font-family: monospace; }
        .hud-val { font-weight: bold; color: #e0f0ff; }
        #controls {
            position: absolute; bottom: 20px; left: 50%; transform: translateX(-50%);
            background: rgba(10, 25, 40, 0.9); padding: 12px 25px; border-radius: 30px;
            border: 1px solid #1e5782; display: flex; align-items: center; gap: 15px; box-shadow: 0 4px 20px rgba(0,0,0,0.6);
        }
        button {
            background: #0088cc; border: none; color: white; padding: 8px 16px;
            border-radius: 20px; font-weight: bold; cursor: pointer; transition: 0.2s;
        }
        button:hover { background: #00aaff; }
        input[type=range] { width: 220px; accent-color: #00d2ff; cursor: pointer; }
        #help {
            position: absolute; top: 15px; right: 15px; background: rgba(10, 25, 40, 0.7);
            padding: 10px 15px; border-radius: 6px; font-size: 12px; color: #a0c0d8;
        }
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head>
<body>
    <div id="hud">
        <h2>BlueROV2 Telemetria</h2>
        <div class="hud-row"><span>Tempo simulato:</span><span id="val-time" class="hud-val">0.0 s</span></div>
        <div class="hud-row"><span>Posizione [X, Y, Z]:</span><span id="val-pos" class="hud-val">[0.0, 0.0, -1.0]</span></div>
        <div class="hud-row"><span>Distanza Target:</span><span id="val-dist" class="hud-val" style="color:#00ff88">3.84 m</span></div>
        <hr style="border: 0; border-top: 1px solid #1e5782; margin: 8px 0;">
        <div class="hud-row"><span>Surge (avanti):</span><span id="val-surge" class="hud-val">+0.00</span></div>
        <div class="hud-row"><span>Sway (laterale):</span><span id="val-sway" class="hud-val">+0.00</span></div>
        <div class="hud-row"><span>Heave (profondità):</span><span id="val-heave" class="hud-val">+0.00</span></div>
        <div class="hud-row"><span>Yaw (rotazione):</span><span id="val-yaw" class="hud-val">+0.00</span></div>
    </div>

    <div id="help">
        Mouse Sinistro: Ruota 3D | Destro: Sposta vista | Rotella: Zoom
    </div>

    <div id="controls">
        <button id="btn-play">Pausa</button>
        <button id="btn-reset">Ricomincia</button>
        <input type="range" id="timeline" min="0" max="__MAX_IDX__" value="0">
    </div>

    <canvas id="canvas3d"></canvas>

    <script>
        const trajectoryData = __DATA_JSON__;
        const targetCoord = __TARGET_COORD__;

        // Scene & Renderer
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x051321);
        scene.fog = new THREE.FogExp2(0x051321, 0.05);

        const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 100);
        camera.position.set(-1.5, 3.5, 4.0);

        const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('canvas3d'), antialias: true });
        renderer.setSize(window.innerWidth, window.innerHeight);

        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.target.set(1.7, 0.7, -1.2);
        controls.update();

        // Lights
        const ambLight = new THREE.AmbientLight(0x336699, 1.3);
        scene.add(ambLight);
        const dirLight = new THREE.DirectionalLight(0xaaddff, 1.5);
        dirLight.position.set(5, 10, 5);
        scene.add(dirLight);

        // Water surface plane at Z = 0
        const waterGeo = new THREE.PlaneGeometry(30, 30);
        const waterMat = new THREE.MeshBasicMaterial({ color: 0x0088cc, transparent: true, opacity: 0.15, wireframe: true });
        const waterPlane = new THREE.Mesh(waterGeo, waterMat);
        waterPlane.rotation.x = -Math.PI / 2;
        scene.add(waterPlane);

        // Grid at Z = -4
        const grid = new THREE.GridHelper(30, 30, 0x114477, 0x082238);
        grid.position.y = -4;
        scene.add(grid);

        // Target Sphere (Radius 0.55m = target_threshold)
        const targetGeo = new THREE.SphereGeometry(0.55, 24, 24);
        const targetMat = new THREE.MeshPhongMaterial({ color: 0xff3333, transparent: true, opacity: 0.55, emissive: 0x440000 });
        const targetSphere = new THREE.Mesh(targetGeo, targetMat);
        targetSphere.position.set(targetCoord[0], targetCoord[2], -targetCoord[1]);
        scene.add(targetSphere);

        const targetWire = new THREE.Mesh(new THREE.SphereGeometry(0.55, 12, 12), new THREE.MeshBasicMaterial({ color: 0xff8888, wireframe: true }));
        targetWire.position.copy(targetSphere.position);
        scene.add(targetWire);

        // Start marker
        const startMarker = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.05, 16), new THREE.MeshBasicMaterial({ color: 0x00ff88 }));
        startMarker.position.set(0, -1.0, 0);
        scene.add(startMarker);

        // Obstacle Pillars (Vertical Cylinders: Radius 0.3m, Height 5.0m, emerging +1.0m above surface)
        const obstaclesList = __OBSTACLES_LIST__;
        const obsGeo = new THREE.CylinderGeometry(0.3, 0.3, 5.0, 32);
        const obsMat = new THREE.MeshPhongMaterial({ color: 0xee2222, specular: 0x555555, shininess: 40 });
        obstaclesList.forEach((coord, i) => {
            const obstacleMesh = new THREE.Mesh(obsGeo, obsMat);
            obstacleMesh.position.set(coord[0], coord[2], -coord[1]);
            scene.add(obstacleMesh);
        });

        // Trajectory Line
        const linePoints = trajectoryData.map(p => new THREE.Vector3(p.x, p.z, -p.y));
        const lineGeo = new THREE.BufferGeometry().setFromPoints(linePoints);
        const lineMat = new THREE.LineBasicMaterial({ color: 0x00d2ff, linewidth: 3 });
        const trajLine = new THREE.Line(lineGeo, lineMat);
        scene.add(trajLine);

        // Robot Model (BlueROV2 stylized)
        const robot = new THREE.Group();
        const bodyGeo = new THREE.CylinderGeometry(0.18, 0.18, 0.55, 16);
        bodyGeo.rotateZ(Math.PI / 2);
        const bodyMat = new THREE.MeshPhongMaterial({ color: 0x1a3355, specular: 0x4488cc });
        const bodyMesh = new THREE.Mesh(bodyGeo, bodyMat);
        robot.add(bodyMesh);

        const domeGeo = new THREE.SphereGeometry(0.18, 16, 16, 0, Math.PI * 2, 0, Math.PI / 2);
        domeGeo.rotateZ(-Math.PI / 2);
        const domeMat = new THREE.MeshPhongMaterial({ color: 0x88ccff, transparent: true, opacity: 0.7 });
        const domeMesh = new THREE.Mesh(domeGeo, domeMat);
        domeMesh.position.set(0.28, 0, 0);
        robot.add(domeMesh);

        // Side buoyancy foams
        const foamMat = new THREE.MeshPhongMaterial({ color: 0x0044aa });
        const foam1 = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.1, 0.1), foamMat);
        foam1.position.set(0, 0.12, 0.18);
        const foam2 = foam1.clone();
        foam2.position.set(0, 0.12, -0.18);
        robot.add(foam1); robot.add(foam2);

        scene.add(robot);

        // Animation Loop
        let currentIndex = 0;
        let isPlaying = true;

        function updateRobot(idx) {
            const pt = trajectoryData[idx];
            robot.position.set(pt.x, pt.z, -pt.y);

            // Orient towards next point
            if (idx < trajectoryData.length - 1) {
                const next = trajectoryData[idx + 1];
                const dir = new THREE.Vector3(next.x - pt.x, next.z - pt.z, -(next.y - pt.y));
                if (dir.lengthSq() > 1e-6) {
                    robot.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), dir.normalize());
                }
            }

            // HUD
            document.getElementById('val-time').innerText = pt.time.toFixed(1) + ' s';
            document.getElementById('val-pos').innerText = `[${pt.x.toFixed(2)}, ${pt.y.toFixed(2)}, ${pt.z.toFixed(2)}]`;
            document.getElementById('val-dist').innerText = pt.dist.toFixed(2) + ' m';
            document.getElementById('val-dist').style.color = pt.dist < 0.45 ? '#00ff88' : '#e0f0ff';
            document.getElementById('val-surge').innerText = (pt.surge >= 0 ? '+' : '') + pt.surge.toFixed(2);
            document.getElementById('val-sway').innerText = (pt.sway >= 0 ? '+' : '') + pt.sway.toFixed(2);
            document.getElementById('val-heave').innerText = (pt.heave >= 0 ? '+' : '') + pt.heave.toFixed(2);
            document.getElementById('val-yaw').innerText = (pt.yaw >= 0 ? '+' : '') + pt.yaw.toFixed(2);
            document.getElementById('timeline').value = idx;
        }

        const btnPlay = document.getElementById('btn-play');
        btnPlay.addEventListener('click', () => {
            isPlaying = !isPlaying;
            btnPlay.innerText = isPlaying ? 'Pausa' : 'Play';
        });

        document.getElementById('btn-reset').addEventListener('click', () => {
            currentIndex = 0;
            updateRobot(0);
            isPlaying = true;
            btnPlay.innerText = 'Pausa';
        });

        document.getElementById('timeline').addEventListener('input', (e) => {
            currentIndex = parseInt(e.target.value);
            updateRobot(currentIndex);
        });

        let frameCounter = 0;
        function animate() {
            requestAnimationFrame(animate);
            frameCounter++;
            if (isPlaying && frameCounter % 3 === 0) {
                if (currentIndex < trajectoryData.length - 1) {
                    currentIndex++;
                    updateRobot(currentIndex);
                } else {
                    isPlaying = false;
                    btnPlay.innerText = 'Rigioca';
                }
            }
            targetWire.rotation.y += 0.01;
            targetWire.rotation.x += 0.005;
            renderer.render(scene, camera);
        }

        updateRobot(0);
        animate();

        window.addEventListener('resize', () => {
            camera.aspect = window.innerWidth / window.innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(window.innerWidth, window.innerHeight);
        });
    </script>
</body>
</html>
"""

html_content = (
    html_template
    .replace('__DATA_JSON__', data_json)
    .replace('__MAX_IDX__', str(len(df) - 1))
    .replace('__TARGET_COORD__', json.dumps(target_coord))
    .replace('__OBS_COORD__', json.dumps(obs_coord))
    .replace('__OBSTACLES_LIST__', json.dumps(obstacles_list))
)
output_html = os.path.join(base_dir, 'bluerov2_3d_viewer.html')
with open(output_html, 'w', encoding='utf-8') as f:
    f.write(html_content)

print(f'bluerov2_3d_viewer.html generato con successo in: {output_html}')


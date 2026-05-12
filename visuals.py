import json
from typing import Optional

import numpy as np
import pandas as pd


def _trajectory_from_events(df: Optional[pd.DataFrame], sample_limit: int = 240):
    if df is None or df.empty:
        return [[0.0, 8.0, 0.0]]

    use_df = df.tail(sample_limit).copy()
    t = use_df["time_s"].to_numpy(dtype=float)
    ch = use_df["uav_channel"].to_numpy(dtype=float)
    step = use_df["step"].to_numpy(dtype=float)

    # Build motion inside a confined 3D box: x/z reflect channel dynamics, y is altitude variation.
    x = -42.0 + (ch / 19.0) * 84.0
    z = np.sin(0.33 * step) * 28.0 + np.cos(0.11 * ch) * 8.0
    y = 8.0 + 3.0 * np.sin(2.5 * t) + 0.12 * ch

    points = [[float(xi), float(yi), float(zi)] for xi, yi, zi in zip(x, y, z)]
    return points if points else [[0.0, 8.0, 0.0]]


def build_digital_twin_html(
    df: Optional[pd.DataFrame],
    defense_mode: bool = False,
    api_base: str = "http://127.0.0.1:8000",
) -> str:
    lock_ratio = 0.0
    pdr_now = 90.0
    if df is not None and not df.empty:
        lock_ratio = float((df["status"] == "LOCKED").mean())
        pdr_now = float(df["pdr_pct"].iloc[-1])

    payload = {
        "trajectory": _trajectory_from_events(df),
        "lock_ratio": lock_ratio,
        "pdr_now": pdr_now,
        "defense_mode": bool(defense_mode),
        "api_base": api_base,
        "since_step": int(df["step"].iloc[-1]) if df is not None and not df.empty else 0,
    }

    json_payload = json.dumps(payload)

    template = """
<!doctype html>
<html>
<head>
    <meta charset=\"utf-8\" />
    <style>
        html, body { margin: 0; background: #05080f; overflow: hidden; }
        #hud {
            position: absolute;
            top: 10px;
            left: 10px;
            color: #d7e6ff;
            font-family: 'Segoe UI', Tahoma, sans-serif;
            font-size: 13px;
            background: rgba(5, 10, 18, 0.72);
            border: 1px solid rgba(122, 173, 255, 0.35);
            border-radius: 8px;
            padding: 8px 10px;
            z-index: 10;
            line-height: 1.35;
        }
        #hud .ok { color: #39ff14; font-weight: 700; }
        #hud .warn { color: #ff5c5c; font-weight: 700; }
    </style>
</head>
<body>
    <div id=\"hud\"></div>
    <script src=\"https://unpkg.com/three@0.160.0/build/three.min.js\"></script>
    <script>
        const DATA = __JSON_PAYLOAD__;
        const W = window.innerWidth;
        const H = 540;

        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x060b14);
        scene.fog = new THREE.FogExp2(0x050a12, 0.012);

        const camera = new THREE.PerspectiveCamera(52, W / H, 0.1, 1000);
        camera.position.set(72, 56, 72);
        camera.lookAt(0, 8, 0);

        const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.setSize(W, H);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.22;
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        document.body.appendChild(renderer.domElement);

        const ambient = new THREE.AmbientLight(0x6d8ab5, 0.38);
        scene.add(ambient);

        const key = new THREE.DirectionalLight(0x8ec5ff, 1.35);
        key.position.set(40, 60, 20);
        key.castShadow = true;
        key.shadow.mapSize.width = 2048;
        key.shadow.mapSize.height = 2048;
        scene.add(key);

        const rim = new THREE.PointLight(0xff6d00, 0.85, 220);
        rim.position.set(-60, 20, -45);
        scene.add(rim);

        const ground = new THREE.Mesh(
            new THREE.PlaneGeometry(100, 100),
            new THREE.MeshStandardMaterial({color: 0x0f1928, roughness: 0.8, metalness: 0.2 })
        );
        ground.rotation.x = -Math.PI / 2;
        ground.receiveShadow = true;
        scene.add(ground);

        const grid = new THREE.GridHelper(100, 20, 0x2f5f86, 0x1f364e);
        grid.position.y = 0.03;
        scene.add(grid);

        const bounds = new THREE.BoxGeometry(90, 34, 90);
        const boxEdges = new THREE.LineSegments(
            new THREE.EdgesGeometry(bounds),
            new THREE.LineBasicMaterial({color: 0x4f80b6, transparent: true, opacity: 0.65 })
        );
        boxEdges.position.set(0, 17, 0);
        scene.add(boxEdges);

        const gcs = new THREE.Group();
        const gcsBase = new THREE.Mesh(
            new THREE.BoxGeometry(8, 3, 8),
            new THREE.MeshStandardMaterial({color: 0x16a34a, emissive: 0x083a1c, emissiveIntensity: 0.75 })
        );
        gcsBase.castShadow = true;
        gcsBase.receiveShadow = true;
        gcs.add(gcsBase);

        const gcsDish = new THREE.Mesh(
            new THREE.SphereGeometry(2.1, 28, 28, 0, Math.PI),
            new THREE.MeshStandardMaterial({color: 0x95c7ff, metalness: 0.55, roughness: 0.3 })
        );
        gcsDish.rotation.x = Math.PI;
        gcsDish.position.y = 2.2;
        gcs.add(gcsDish);
        gcs.position.set(30, 1.5, 30);
        scene.add(gcs);

        const jammer = new THREE.Group();
        const jamBody = new THREE.Mesh(
            new THREE.CylinderGeometry(2.2, 2.8, 6, 20),
            new THREE.MeshStandardMaterial({color: 0xff8c00, emissive: 0x5f2d00, emissiveIntensity: 0.7 })
        );
        jamBody.castShadow = true;
        jammer.add(jamBody);
        jammer.position.set(-32, 3.0, -30);
        scene.add(jammer);

        const beamMat = new THREE.MeshBasicMaterial({
        color: DATA.lock_ratio > 0.45 && !DATA.defense_mode ? 0xff1f1f : 0xff8c00,
            transparent: true,
            opacity: 0.34,
            side: THREE.DoubleSide
        });
        const jammerBeam = new THREE.Mesh(new THREE.ConeGeometry(4.2, 28, 28, 1, true), beamMat);
        jammerBeam.position.set(-32, 7, -30);
        jammerBeam.castShadow = false;
        scene.add(jammerBeam);

        const drone = new THREE.Group();
        const droneCore = new THREE.Mesh(
            new THREE.BoxGeometry(5.0, 1.2, 3.0),
            new THREE.MeshStandardMaterial({color: 0x3fa7ff, metalness: 0.75, roughness: 0.22 })
        );
        droneCore.castShadow = true;
        drone.add(droneCore);

        const armGeom = new THREE.BoxGeometry(8.0, 0.25, 0.25);
        const armMat = new THREE.MeshStandardMaterial({color: 0x91b9de, metalness: 0.55, roughness: 0.4 });
        const armA = new THREE.Mesh(armGeom, armMat);
        const armB = new THREE.Mesh(armGeom, armMat);
        armB.rotation.y = Math.PI / 2;
        drone.add(armA);
        drone.add(armB);

        const rotorGeom = new THREE.CylinderGeometry(0.9, 0.9, 0.1, 20);
        const rotorMat = new THREE.MeshStandardMaterial({color: 0xeaf2ff, metalness: 0.3, roughness: 0.6 });
        const rotorOffsets = [[3.7,0,1.2],[-3.7,0,1.2],[3.7,0,-1.2],[-3.7,0,-1.2]];
        const rotors = [];
        rotorOffsets.forEach((p) => {
            const r = new THREE.Mesh(rotorGeom, rotorMat);
            r.rotation.x = Math.PI / 2;
            r.position.set(p[0], 0.35, p[2]);
            drone.add(r);
            rotors.push(r);
        });
        scene.add(drone);

        const linkMat = new THREE.LineBasicMaterial({color: 0x39ff14, transparent: true, opacity: 0.92 });
        const linkGeom = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(30, 3.5, 30),
            new THREE.Vector3(0, 8, 0)
        ]);
        const gcsLink = new THREE.Line(linkGeom, linkMat);
        scene.add(gcsLink);

        const trailMaterial = new THREE.LineBasicMaterial({color: 0x63b3ff, transparent: true, opacity: 0.55 });
        const trailGeometry = new THREE.BufferGeometry();
        const trailLine = new THREE.Line(trailGeometry, trailMaterial);
        scene.add(trailLine);

        const path = (DATA.trajectory || [[0, 8, 0]]).map((p) => new THREE.Vector3(p[0], p[1], p[2]));
        let idx = 0;
        let alpha = 0.0;
        let sinceStep = Number(DATA.since_step || 0);
        let eventTotal = Math.max(path.length, 1);
        let lockCount = Math.round((Number(DATA.lock_ratio || 0) * eventTotal));
        let simFinished = false;
        let finalVerdict = null;

        const hud = document.getElementById('hud');
        const hudStatus = () => {
            const lockRatio = lockCount / Math.max(eventTotal, 1);
            const stateClass = (DATA.pdr_now > 20 || DATA.defense_mode) ? 'ok' : 'warn';
            const stateText = (DATA.pdr_now > 20 || DATA.defense_mode) ? 'COMMS STABLE' : 'LINK COLLAPSE';
            const verdict = finalVerdict || 'LIVE';
            hud.innerHTML = `
                <div><b>3D Battlespace:</b> Confined 90m x 90m x 34m</div>
                <div><b>Mode:</b> ${DATA.defense_mode ? 'DEFENSE (QRNG)' : 'OFFENSIVE JAMMING'}</div>
                <div><b>Pattern Lock:</b> ${(lockRatio * 100).toFixed(1)}%</div>
                <div><b>PDR:</b> ${Number(DATA.pdr_now).toFixed(1)}%</div>
                <div><b>Run State:</b> ${verdict}</div>
                <div class="${stateClass}">${stateText}</div>
            `;
        };
        hudStatus();

        function pointFromEvent(e) {
            const ch = Number(e.uav_channel || 0);
            const step = Number(e.step || 0);
            const t = Number(e.time_s || 0);
            const x = -42.0 + (ch / 19.0) * 84.0;
            const z = Math.sin(0.33 * step) * 28.0 + Math.cos(0.11 * ch) * 8.0;
            const y = 8.0 + 3.0 * Math.sin(2.5 * t) + 0.12 * ch;
            return new THREE.Vector3(x, y, z);
        }

        async function pullLiveTelemetry() {
            try {
                const url = `${DATA.api_base}/simulation/live?since_step=${sinceStep}`;
                const resp = await fetch(url, { cache: 'no-store' });
                if (!resp.ok) {
                    return;
                }
                const payload = await resp.json();
                if (payload.status === 'completed') {
                    simFinished = true;
                }
                const events = payload.events || [];
                if (events.length === 0) {
                    if (simFinished) {
                        finalVerdict = (Number(DATA.pdr_now) <= 20 || lockCount / Math.max(eventTotal, 1) >= 0.45) ? 'JAMMED' : 'NOT JAMMED';
                        hudStatus();
                        clearInterval(pollTimer);
                    }
                    return;
                }

                for (const ev of events) {
                    path.push(pointFromEvent(ev));
                    eventTotal += 1;
                    if (ev.status === 'LOCKED') {
                        lockCount += 1;
                    }
                    if (ev.pdr_pct !== undefined && ev.pdr_pct !== null) {
                        DATA.pdr_now = Number(ev.pdr_pct);
                    }
                }
                const last = events[events.length - 1];
                sinceStep = Number(last.step || sinceStep);

                if (simFinished) {
                    finalVerdict = (Number(DATA.pdr_now) <= 20 || lockCount / Math.max(eventTotal, 1) >= 0.45) ? 'JAMMED' : 'NOT JAMMED';
                    hudStatus();
                    clearInterval(pollTimer);
                }
                else {
                    hudStatus();
                }
            } catch (_) {
                // Keep the animation running even if one polling attempt fails.
            }
        }

        const pollTimer = setInterval(pullLiveTelemetry, 140);

        function updateTrail(curIdx) {
            const tail = path.slice(Math.max(0, curIdx - 60), curIdx + 1);
            trailGeometry.setFromPoints(tail);
        }

        function animate() {
            requestAnimationFrame(animate);

            if (!simFinished) {
                const a = path[idx];
                const b = path[Math.min(idx + 1, path.length - 1)];
                alpha += 0.025;
                if (alpha >= 1.0) {
                    alpha = 0.0;
                    idx = Math.min(idx + 1, path.length - 1);
                }

                drone.position.lerpVectors(a, b, alpha);
                drone.position.x = Math.max(-44, Math.min(44, drone.position.x));
                drone.position.y = Math.max(3, Math.min(30, drone.position.y));
                drone.position.z = Math.max(-44, Math.min(44, drone.position.z));

                drone.rotation.y += 0.015;
                rotors.forEach((r, i) => {
                    r.rotation.z += 0.55 + i * 0.02;
                });

                const pulse = 0.5 + 0.5 * Math.sin(performance.now() * 0.009);
                if (DATA.pdr_now > 20 || DATA.defense_mode) {
                    gcsLink.visible = true;
                    gcsLink.material.opacity = 0.45 + 0.5 * pulse;
                } else {
                    gcsLink.visible = false;
                }

                const linkPos = gcsLink.geometry.attributes.position.array;
                linkPos[3] = drone.position.x;
                linkPos[4] = drone.position.y;
                linkPos[5] = drone.position.z;
                gcsLink.geometry.attributes.position.needsUpdate = true;

                const jammerPos = jammer.position.clone();
                const target = drone.position.clone();
                const dir = target.clone().sub(jammerPos);
                const len = Math.max(8.0, dir.length());

                jammerBeam.scale.set(1.0, Math.min(len / 28.0, 2.2), 1.0);
                jammerBeam.position.copy(jammerPos.clone().add(new THREE.Vector3(0, 4, 0)));
                jammerBeam.lookAt(target);
                jammerBeam.rotateX(Math.PI / 2);

                beamMat.opacity = DATA.lock_ratio > 0.45 && !DATA.defense_mode ? 0.58 : 0.26;

                updateTrail(idx);

                camera.position.x = 74 * Math.cos(performance.now() * 0.00016);
                camera.position.z = 74 * Math.sin(performance.now() * 0.00016);
                camera.position.y = 54 + 2 * Math.sin(performance.now() * 0.0004);
                camera.lookAt(0, 9, 0);
            } else {
                camera.lookAt(0, 9, 0);
            }

            renderer.render(scene, camera);
        }

        animate();
    </script>
</body>
</html>
"""

    return template.replace("__JSON_PAYLOAD__", json_payload)

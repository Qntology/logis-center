use rcgen::{CertificateParams, KeyPair, PKCS_ECDSA_P256_SHA256, DistinguishedName};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use tokio::net::{TcpListener, TcpStream};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use serde::{Serialize, Deserialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{Mutex, mpsc};
use once_cell::sync::Lazy;
// 🌟 [추가] 실시간 시드 변경 및 포트 중복(10048) 차단을 위한 Atomic 패키지
use std::sync::atomic::{AtomicU64, AtomicBool, Ordering};

// [NEW] 대기 중인 응답 소켓들을 관리하기 위한 글로벌 맵
static PENDING_ANSWERS: Lazy<Arc<Mutex<HashMap<String, mpsc::Sender<String>>>>> = Lazy::new(|| {
    Arc::new(Mutex::new(HashMap::new()))
});

// 🌟 [추가] 백엔드가 실시간으로 바라볼 시드 저장소 및 리스너 생존 상태
static ACTIVE_SEED: AtomicU64 = AtomicU64::new(0);
static LISTENER_STARTED: AtomicBool = AtomicBool::new(false);

#[derive(Serialize, Deserialize, Debug)]
pub struct SignalMessage {
    pub seed: u64,
    pub sdp: String,
}

pub fn get_deterministic_cert(seed_num: u64) -> (String, String) {
    let _rng = ChaCha20Rng::seed_from_u64(seed_num);
    let key_pair = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).unwrap();
    let mut params = CertificateParams::new(vec!["LocalNode".to_string()]).unwrap();
    params.distinguished_name = DistinguishedName::new();
    params.distinguished_name.push(rcgen::DnType::CommonName, "LocalNode");
    let cert = params.self_signed(&key_pair).unwrap();
    (cert.pem(), key_pair.serialize_pem())
}

pub fn get_my_full_ip() -> String {
    let socket = match std::net::UdpSocket::bind("0.0.0.0:0") {
        Ok(s) => s,
        Err(_) => return "127.0.0.1".to_string(),
    };
    if socket.connect("8.8.8.8:80").is_err() {
        return "127.0.0.1".to_string();
    }
    match socket.local_addr() {
        Ok(addr) => addr.ip().to_string(),
        Err(_) => "127.0.0.1".to_string(),
    }
}

pub fn get_local_network_prefix() -> String {
    let ip = get_my_full_ip();
    let parts: Vec<&str> = ip.split('.').collect();
    if parts.len() == 4 {
        format!("{}.{}", parts[0], parts[1])
    } else {
        "192.168".to_string()
    }
}

/// Returns `true` strictly for RFC1918 private LAN, link-local, ULA, or loopback addresses (Rule 5).
pub fn is_private_lan_or_loopback_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                mapped.is_loopback() || mapped.is_private() || mapped.is_link_local()
            } else {
                v6.is_loopback()
                    || (v6.segments()[0] & 0xfe00) == 0xfc00
                    || (v6.segments()[0] & 0xffc0) == 0xfe80
            }
        }
    }
}

/// Rejects invalid or public WAN signaling peer IPs so WebRTC signaling stays strictly within local LAN (Rule 5).
pub fn ensure_local_lan_ip(raw_ip: &str) -> Result<std::net::IpAddr, String> {
    let trimmed = raw_ip.trim();
    let ip: std::net::IpAddr = trimmed
        .parse()
        .map_err(|_| format!("invalid signaling peer IP: '{trimmed}'"))?;
    if !is_private_lan_or_loopback_ip(ip) {
        return Err(format!("rejected non-RFC1918 / WAN signaling peer IP: {ip}"));
    }
    Ok(ip)
}

pub fn resolve_signal_bind_ip() -> std::net::IpAddr {
    let probed = get_my_full_ip();
    probed
        .trim()
        .parse::<std::net::IpAddr>()
        .ok()
        .filter(|&ip| is_private_lan_or_loopback_ip(ip))
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST))
}

// TCP 시그널링 리스너 (Answer 회신 대기 기능 포함)
pub fn start_signal_listener(app_handle: crate::sink::Sink, seed: u64) {
    // 🌟 [CRITICAL FIX] 명령이 들어올 때마다 시드(Seed) 번호만 최신화합니다.
    ACTIVE_SEED.store(seed, Ordering::SeqCst);
    
    // 🌟 [CRITICAL FIX] 이미 9999 포트가 열려있다면, 포트 충돌(os error 10048)을 방지하기 위해 여기서 튕겨냅니다.
    if LISTENER_STARTED.swap(true, Ordering::SeqCst) {
        println!("[SIGNAL] Listener already running. Seed updated to: {}", seed);
        return;
    }

    tokio::spawn(async move {
        let bind_addr = std::net::SocketAddr::new(resolve_signal_bind_ip(), 9999);
        let listener = match TcpListener::bind(bind_addr).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[SIGNAL] Failed to bind {}: {}", bind_addr, e);
                LISTENER_STARTED.store(false, Ordering::SeqCst);
                return;
            }
        };
        println!("[SIGNAL] Listening on {} for seed: {}", bind_addr, seed);

        loop {
            if let Ok((mut socket, addr)) = listener.accept().await {
                if !is_private_lan_or_loopback_ip(addr.ip()) {
                    eprintln!("[SIGNAL] Rejected non-LAN peer connection from {}", addr.ip());
                    continue;
                }
                let app_handle_clone = app_handle.clone();
                let ip_str = addr.ip().to_string();
                
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 1024 * 16];
                    if let Ok(n) = socket.read(&mut buf).await {
                        if let Ok(msg) = serde_json::from_slice::<SignalMessage>(&buf[..n]) {
                            // 🌟 [CRITICAL FIX] 고정된 매개변수가 아닌 실시간으로 업데이트되는 ACTIVE_SEED를 검사합니다!
                            let current_seed = ACTIVE_SEED.load(Ordering::SeqCst);
                            if msg.seed == current_seed {
                                println!("[SIGNAL] Seed match from {}. Offer received.", ip_str);
                                
                                // Answer를 전달받을 채널 생성
                                let (tx, mut rx) = mpsc::channel::<String>(1);
                                {
                                    let mut map = PENDING_ANSWERS.lock().await;
                                    map.insert(ip_str.clone(), tx);
                                }

                                let _ = app_handle_clone.emit("webrtc-offer", (msg.sdp, ip_str.clone()));

                                // 프론트엔드로부터 Answer가 올 때까지 대기 (최대 10초)
                                tokio::select! {
                                    Some(answer_sdp) = rx.recv() => {
                                        let resp = SignalMessage { seed, sdp: answer_sdp };
                                        if let Ok(json) = serde_json::to_vec(&resp) {
                                            let _ = socket.write_all(&json).await;
                                            println!("[SIGNAL] Answer sent back to {}", ip_str);
                                        }
                                    }
                                    _ = tokio::time::sleep(std::time::Duration::from_secs(10)) => {
                                        println!("[SIGNAL] Timeout waiting for answer from {}", ip_str);
                                    }
                                }
                                
                                // 작업 완료 후 맵에서 제거
                                let mut map = PENDING_ANSWERS.lock().await;
                                map.remove(&ip_str);
                            }
                        }
                    }
                });
            }
        }
    });
}

pub async fn send_signal_offer(target_ip: String, seed: u64, sdp: String) -> Result<String, String> {
    let safe_ip = ensure_local_lan_ip(&target_ip)?;
    let mut stream = TcpStream::connect(std::net::SocketAddr::new(safe_ip, 9999)).await.map_err(|e| e.to_string())?;
    let msg = SignalMessage { seed, sdp };
    let json = serde_json::to_vec(&msg).map_err(|e| e.to_string())?;
    stream.write_all(&json).await.map_err(|e| e.to_string())?;
    
    // 상대방의 Answer 대기
    let mut buf = vec![0u8; 1024 * 16];
    let n = stream.read(&mut buf).await.map_err(|e| e.to_string())?;
    let resp: SignalMessage = serde_json::from_slice(&buf[..n]).map_err(|e| e.to_string())?;
    
    Ok(resp.sdp)
}

pub async fn submit_signal_answer(target_ip: String, sdp: String) -> Result<(), String> {
    let safe_ip = ensure_local_lan_ip(&target_ip)?.to_string();
    let map = PENDING_ANSWERS.lock().await;
    if let Some(tx) = map.get(&safe_ip) {
        let _ = tx.send(sdp).await;
        Ok(())
    } else {
        Err(format!("No pending session for IP: {}", safe_ip))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signaling_guard_permits_rfc1918_and_loopback_and_blocks_public_wan() {
        assert!(ensure_local_lan_ip("127.0.0.1").is_ok());
        assert!(ensure_local_lan_ip("::1").is_ok());
        assert!(ensure_local_lan_ip("192.168.1.42").is_ok());
        assert!(ensure_local_lan_ip("10.0.4.18").is_ok());
        assert!(ensure_local_lan_ip("172.16.0.5").is_ok());
        assert!(ensure_local_lan_ip("fc00::1").is_ok());

        assert!(ensure_local_lan_ip("0.0.0.0").is_err());
        assert!(ensure_local_lan_ip("8.8.8.8").is_err());
        assert!(ensure_local_lan_ip("1.1.1.1").is_err());
        assert!(ensure_local_lan_ip("203.0.113.5").is_err());
        assert!(ensure_local_lan_ip("172.32.0.1").is_err());

        let bind_ip = resolve_signal_bind_ip();
        assert!(is_private_lan_or_loopback_ip(bind_ip));
    }
}

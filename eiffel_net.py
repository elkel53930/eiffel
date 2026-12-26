"""
2台構成(1号機/2号機)でのユニット間通信。

1号機と2号機は同一LAN上で動作し、IPアドレスを事前設定せずに済むよう zeroconf(mDNS)で
互いを見つける。1号機だけが自分をzeroconfに公開し、2号機はそれを探して見つけ次第
検出結果をHTTPでPOSTする(1号機からのpull方式ではなく2号機からのpush方式)。

    advertise_primary(...)  : 1号機用。自身をzeroconfに公開し続ける。
    discover_primary(...)   : 2号機用。1号機を見つけ次第 on_found(ip, port) を呼ぶ。
    post_json(...)          : 標準ライブラリだけでJSONをPOSTする(requests依存を避ける)。

前提: pip install zeroconf (このモジュール自体は role: standalone のときは使われない)。
"""

import json
import socket
import urllib.error
import urllib.request

from zeroconf import ServiceInfo, ServiceBrowser, ServiceListener, Zeroconf


def _local_ip():
    """実際にLANへ出て行く際に使われるインターフェースのIPを得る(パケットは送らない)。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def advertise_primary(service_type, instance_name, port):
    """
    1号機を起動している間、zeroconfで自身を(role=primaryとして)公開し続ける。
    戻り値のZeroconfインスタンスは、参照を保持し続けないと公開が止まってしまうので
    呼び出し側でプロセス終了まで変数に保持しておくこと。
    """
    info = ServiceInfo(
        service_type,
        f"{instance_name}.{service_type}",
        port=port,
        properties={"role": "primary"},
        parsed_addresses=[_local_ip()],
    )
    zc = Zeroconf()
    zc.register_service(info)
    return zc


class _PrimaryListener(ServiceListener):
    def __init__(self, on_found):
        self._on_found = on_found

    def add_service(self, zc, type_, name):
        self._resolve(zc, type_, name)

    def update_service(self, zc, type_, name):
        self._resolve(zc, type_, name)

    def remove_service(self, zc, type_, name):
        pass

    def _resolve(self, zc, type_, name):
        info = zc.get_service_info(type_, name)
        if info is None:
            return
        # role=primaryを名乗るサービスだけ拾う(将来2号機も何か公開するようになった場合の誤発見対策)。
        if (info.properties or {}).get(b"role") != b"primary":
            return
        addresses = info.parsed_addresses()
        if not addresses:
            return
        self._on_found(addresses[0], info.port)


def discover_primary(service_type, on_found):
    """
    2号機を起動している間、1号機をzeroconfで探し続ける。見つかる/アドレスが変わるたびに
    on_found(ip, port) を呼ぶ。戻り値のZeroconfインスタンスはadvertise_primary同様、
    呼び出し側で保持しておくこと。
    """
    zc = Zeroconf()
    ServiceBrowser(zc, service_type, _PrimaryListener(on_found))
    return zc


def post_json(ip, port, path, obj, timeout=1.0):
    """標準ライブラリだけでJSONをPOSTし、応答のJSONを返す。失敗時は例外を送出する。"""
    data = json.dumps(obj).encode("utf-8")
    req = urllib.request.Request(
        f"http://{ip}:{port}{path}", data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())

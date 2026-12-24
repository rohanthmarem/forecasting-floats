import io, sys, zipfile, requests

class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.pos = 0
        self.size = int(requests.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])
        self.session = requests.Session()
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        data = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120).content
        self.pos += len(data)
        return data
    def readinto(self, b):
        data = self.read(len(b)); b[:len(data)] = data; return len(data)

url = sys.argv[1]
archive = zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 20))
if len(sys.argv) == 2:
    for info in archive.infolist():
        print(info.file_size, info.compress_size, info.filename)
else:
    for member in sys.argv[3:]:
        target = sys.argv[2] + "/" + member.replace("/", "__")
        with archive.open(member) as src, open(target, "wb") as dst:
            dst.write(src.read())
        print("extracted", target)

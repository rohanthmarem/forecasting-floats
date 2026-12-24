(() => {
  const parts = DATA_PARTS;
  const base = 'https://forecasting-floats.pages.dev/#appendix';
  const status = document.getElementById('download-status');
  for (const link of document.querySelectorAll('[data-archive]')) {
    const name = link.dataset.archive;
    if (location.protocol === 'file:') {
      link.href = base;
      link.removeAttribute('download');
      continue;
    }
    if (!parts[name]) continue;
    link.addEventListener('click', async event => {
      event.preventDefault();
      if (link.getAttribute('aria-busy') === 'true') return;
      link.setAttribute('aria-busy','true');
      status.textContent = 'Preparing ' + name + '…';
      try {
        const buffers = await Promise.all(parts[name].map(async part => {
          const response = await fetch('data/' + part);
          if (!response.ok) throw Error(part);
          return response.arrayBuffer();
        }));
        let file = new Blob(buffers);
        if (name === 'monthly-checkpoints.csv') {
          file = await new Response(file.stream().pipeThrough(new DecompressionStream('gzip'))).blob();
        }
        const a = document.createElement('a');
        a.href = URL.createObjectURL(file);
        a.download = name;
        document.body.append(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href),60000);
        status.textContent = '';
      } catch {
        status.textContent = 'Could not download ' + name + '. Please try again.';
      } finally {
        link.removeAttribute('aria-busy');
      }
    });
  }
})();

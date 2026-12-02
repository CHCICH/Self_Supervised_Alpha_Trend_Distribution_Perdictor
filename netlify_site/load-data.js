"use strict";

async function loadGalleryScripts() {
  const scripts = [...document.querySelectorAll("script[data-gallery-src]")];
  const downloads = scripts.map(async tag => {
    const source = tag.dataset.gallerySrc;
    if (!source.endsWith(".gz")) return source;
    const chunks = await Promise.all(source.split(" ").map(async part => {
      const response = await fetch(part);
      if (!response.ok) throw new Error(`Could not download ${part} (${response.status})`);
      return response.arrayBuffer();
    }));
    const decoded = new Blob(chunks).stream().pipeThrough(new DecompressionStream("gzip"));
    const script = await new Response(decoded, {headers: {"Content-Type": "text/javascript"}}).blob();
    return URL.createObjectURL(script);
  });

  const urls = await Promise.all(downloads);
  for (const url of urls) {
    try {
      await new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = url;
        script.onload = resolve;
        script.onerror = () => reject(new Error(`Could not load ${url}`));
        document.head.append(script);
      });
    } finally {
      if (url.startsWith("blob:")) URL.revokeObjectURL(url);
    }
  }
}

loadGalleryScripts().catch(error => {
  console.error(error);
  const message = document.createElement("p");
  message.setAttribute("role", "alert");
  message.textContent = "The gallery data could not load. Refresh the page to retry.";
  document.body.prepend(message);
});

// === Scroll-reveal IntersectionObserver ===
(function () {
  const targets = document.querySelectorAll(
    '.section-header, .approach-step, .approach-insight, .unh-card, ' +
    '.unh-reasons .reason-item, .manifold-embed-wrapper, .evolution-section, ' +
    '.betti-card, .tda-callout, .tda-image-block, .dcf-scenario, .signal-item, ' +
    '.earnings-callout, .sensitivity-table-wrap, .honesty-callout, .backtest-grid, ' +
    '.phase-card, .fork-diagram, .thesis-summary'
  );

  if (!('IntersectionObserver' in window)) {
    targets.forEach(el => el.classList.add('in-view'));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('in-view');
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.08, rootMargin: '0px 0px -40px 0px' }
  );

  targets.forEach(el => observer.observe(el));
})();

// === Active nav link tracking ===
(function () {
  const sections = document.querySelectorAll('section[id]');
  const navLinks = document.querySelectorAll('.nav-links a');
  const nav = document.getElementById('topNav');
  let lastScroll = 0;

  if (!sections.length || !navLinks.length) return;

  function updateActiveLink() {
    const scrollY = window.scrollY + 120;
    let currentId = '';

    sections.forEach(section => {
      if (section.offsetTop <= scrollY) {
        currentId = section.id;
      }
    });

    navLinks.forEach(link => {
      link.classList.toggle('active', link.getAttribute('href') === '#' + currentId);
    });
  }

  // Show/hide nav on scroll
  function handleNavVisibility() {
    const currentScroll = window.scrollY;
    if (currentScroll < 100) {
      nav.classList.remove('hidden');
    } else if (currentScroll > lastScroll + 10) {
      nav.classList.add('hidden');
    } else if (currentScroll < lastScroll - 10) {
      nav.classList.remove('hidden');
    }
    lastScroll = currentScroll;
  }

  let ticking = false;
  window.addEventListener('scroll', () => {
    if (!ticking) {
      requestAnimationFrame(() => {
        updateActiveLink();
        handleNavVisibility();
        ticking = false;
      });
      ticking = true;
    }
  }, { passive: true });

  updateActiveLink();
})();

// === Smooth scroll for nav links ===
document.querySelectorAll('.nav-links a').forEach(link => {
  link.addEventListener('click', (e) => {
    const href = link.getAttribute('href');
    if (href && href.startsWith('#')) {
      e.preventDefault();
      const target = document.querySelector(href);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  });
});

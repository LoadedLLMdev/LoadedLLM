import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { ArrowDownAZ, ArrowDownWideNarrow, ArrowUpNarrowWide, CalendarArrowDown, CalendarArrowUp, Check, ChevronDown } from 'lucide-react';

const options = [
  { id: 'recent', label: 'Newest first', icon: CalendarArrowDown },
  { id: 'oldest', label: 'Oldest first', icon: CalendarArrowUp },
  { id: 'name', label: 'Name A–Z', icon: ArrowDownAZ },
  { id: 'largest', label: 'Largest first', icon: ArrowDownWideNarrow },
  { id: 'smallest', label: 'Smallest first', icon: ArrowUpNarrowWide },
];

export function SortMenu({value, onChange}: {value: string; onChange: (id: string) => void}) {
  return <ChoiceMenu label="Sort models" value={value} onChange={onChange} options={options} sort/>;
}

type Choice = {id: string; label: string; icon?: typeof Check; detail?: string; size?: string};

export function ChoiceMenu({label, options, value, onChange, sort = false}: {
  label: string; options: Choice[]; value: string; onChange: (id: string) => void; sort?: boolean;
}) {
  const current = options.find(o => o.id === value) ?? options[0];
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const id = useId();

  function close() {
    setOpen(false);
    trigger.current?.focus({preventScroll:true});
  }
  useLayoutEffect(() => {
    if (!open) return;
    const panel = menu.current!;
    panel.showPopover();
    function position() {
      const rect = trigger.current!.getBoundingClientRect();
      const above = rect.top - 64;
      const footer = document.querySelector('.storage-status')?.getBoundingClientRect();
      const below = (footer?.top || window.innerHeight) - rect.bottom - 14;
      const flip = below < panel.scrollHeight && above > below;
      panel.style.maxHeight = Math.max(90, flip ? above : below) + 'px';
      panel.style.top = (flip ? rect.top - panel.offsetHeight - 7 : rect.bottom + 7) + 'px';
      const left = sort ? rect.right - panel.offsetWidth : rect.left;
      panel.style.left = Math.max(10, Math.min(left, window.innerWidth - panel.offsetWidth - 10)) + 'px';
    }
    position();
    const active = panel.querySelector<HTMLButtonElement>('[aria-checked=true]');
    active?.focus({preventScroll:true});
    if (active) panel.scrollTop = active.offsetTop - (panel.clientHeight - active.offsetHeight) / 2;
    function scroll(event: Event) {
      if (event.target !== panel) setOpen(false);
    }
    window.addEventListener('scroll', scroll, true);
    window.addEventListener('resize', position);
    return () => {
      window.removeEventListener('scroll', scroll, true);
      window.removeEventListener('resize', position);
    };
  }, [open]);
  useEffect(() => {
    if (!open) return;
    function outside(event: PointerEvent) {
      if (!trigger.current?.parentElement?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener('pointerdown', outside);
    return () => document.removeEventListener('pointerdown', outside);
  }, [open]);

  return <span className={sort ? "sort-wrap" : "variant-wrap"} onMouseDown={event => {
    // Keep focus inside the menu until the click completes, including on Safari.
    if (open && event.button === 0) event.preventDefault();
  }} onBlur={event => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }} onKeyDown={event => {
    if (event.key === 'Escape' && open) { event.preventDefault(); close(); return; }
    if (!['ArrowDown','ArrowUp','Home','End'].includes(event.key)) return;
    event.preventDefault();
    if (!open) { setOpen(true); return; }
    const items = Array.from(menu.current!.querySelectorAll('button'));
    const step = event.key === 'ArrowDown' ? 1 : -1;
    const index = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1 :
      (items.indexOf(document.activeElement as HTMLButtonElement) + step + items.length) % items.length;
    items[index].focus();
  }}>
    <button ref={trigger} className={sort ? "sort-trigger" : "variant-trigger"} aria-label={`${label}, ${current.label}`} aria-expanded={open}
      aria-haspopup="menu" aria-controls={open ? id : undefined} onClick={() => setOpen(!open)}>
      {current.icon && <current.icon size={17}/>}<span>{current.label}</span><ChevronDown size={15}/>
    </button>
    {open && <span popover="manual" className={sort ? "sort-menu" : "sort-menu variant-menu"} role="menu" id={id} ref={menu} aria-label={label}>
      {options.map(item => <button role="menuitemradio" tabIndex={-1} key={item.id} aria-checked={value === item.id}
        onClick={() => { onChange(item.id); close(); }}>
        {item.icon && <item.icon size={17}/>}{item.label}
        {!sort && <><small>{item.detail}</small><small>{item.size}</small></>}{value === item.id && <Check size={16} strokeWidth={2.5}/>}
      </button>)}
    </span>}
  </span>;
}

-- Ace (3-003R): The [Job (Class Zero Cadet)] Forwards other than Ace you
-- control gain +1000 power.
-- Cut Cards 《S》《火》: Choose 1 Forward. Reveal the top 4 cards of your
-- deck. For each [Job (Class Zero Cadet)] revealed this way, deal it 4000
-- damage. Then, place the revealed cards at the bottom of your deck in any
-- order.
return {
    power_grants = { { amount = 1000, job = "Class Zero Cadet", exclude_self = true } },
    activated = {
        cp_cost = { "Fire" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if not target then return end
            local revealed = ctx:reveal_top(4)
            local hits = ctx:count_cards(revealed, { job = "Class Zero Cadet" })
            -- "For each ..." is one damage event (Game Research ruling).
            if hits > 0 then target:deal_damage(4000 * hits) end
            ctx:put_cards_on_bottom(revealed)
        end,
    },
}

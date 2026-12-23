-- Reeve (Backup): Reeve cannot be chosen by your opponent's Summons or
-- abilities. Inspire 《S》《Dull》: Search for 1 [Card Name (Cait Sith)] and add
-- it to your hand.
return {
    unselectable_by = { { kind = "any", opponent = true } },
    activated = {
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            ctx:search_card_name("Cait Sith")
        end,
    },
}

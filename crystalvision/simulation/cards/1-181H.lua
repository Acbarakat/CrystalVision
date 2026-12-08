-- Onion Knight: Haste; pay 1 and dull to return it to hand and play a same-name card.
return {
    keywords = { "Haste" },
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        turn_only = true, -- "You can only use this ability during your turn."
        on_resolve = function(ctx)
            local source = ctx:source()
            if not source then return end
            source:return_to_hand()
            if ctx:may() then ctx:play_character_from_hand("Onion Knight") end
        end,
    },
}

-- Gladiator (4-126R): 《水》《ダル》, put Gladiator into the Break Zone: Choose 1
-- [Job (Standard Unit)] Forward of cost 3 or less in your Break Zone. Play it
-- onto the field. You can only use this ability during your turn.
local UNIT = { zone = "break_zone", kind = "Forward", job = "Standard Unit", max_cost = 3 }
return {
    activated = {
        cp_cost = { "Water" },
        dull_source = true,
        discard_source = true,
        turn_only = true,
        condition = function(ctx) return ctx:has_card(UNIT) end,
        on_resolve = function(ctx)
            local cards = ctx:select_cards(UNIT)
            if cards[1] then ctx:play_card(cards[1]) end
        end,
    },
}

-- Zemus (5-108L): 《X》《ダル》: Choose 1 Lightning Forward in your Break Zone. If
-- its cost is X, play it onto the field. You can only use this ability during
-- your Main Phase.
local CARD = { kind = "Forward", element = "Lightning" }
return {
    activated = {
        x_cost = true,
        dull_source = true,
        turn_only = true,
        condition = function(ctx)
            local phase = ctx.game.state.phase -- a str enum: a string in Lua
            return (phase == "main_1" or phase == "main_2") and ctx:has_card(CARD)
        end,
        on_resolve = function(ctx)
            local cards = ctx:select_cards({ kind = "Forward", element = "Lightning", cost = { ctx:x_value() } })
            if cards[1] then ctx:play_card(cards[1]) end
        end,
    },
}

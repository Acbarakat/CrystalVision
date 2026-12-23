-- Lenna (3-144L): When Lenna enters the field, choose 1 Water Forward of
-- cost 2 or less in your Break Zone. Play it onto the field.
-- Arise 《S》《水》《水》《水》《水》《ダル》: Choose 1 Forward other than Light
-- or Dark in your Break Zone. Play it onto the field. You can only use this
-- ability during your turn.
local ARISE = { zone = "break_zone", kind = "Forward", exclude_element = { "Light", "Dark" } }
return {
    on_enter = function(ctx)
        local cards = ctx:select_cards({ zone = "break_zone", kind = "Forward", element = "Water", max_cost = 2 })
        if cards[1] then ctx:play_card(cards[1]) end
    end,
    activated = {
        cp_cost = { "Water", "Water", "Water", "Water" },
        dull_source = true,
        special_discard = true,
        turn_only = true,
        condition = function(ctx) return ctx:has_card(ARISE) end,
        on_resolve = function(ctx)
            local cards = ctx:select_cards(ARISE)
            if cards[1] then ctx:play_card(cards[1]) end
        end,
    },
}

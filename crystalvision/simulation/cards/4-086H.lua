-- Tama (4-086H): When Tama enters the field, choose 1 Earth Forward of cost 5
-- or less in your Break Zone. Play it onto the field.
-- 《6》《ダル》, put Tama into the Break Zone: choose 1 Earth Forward of cost 5 or
-- less in your Break Zone. Play it onto the field dull. You can only use this
-- ability during your turn.
local EARTH = { zone = "break_zone", kind = "Forward", element = "Earth", max_cost = 5 }
local function revive(ctx, dull)
    local cards = ctx:select_cards(EARTH)
    if cards[1] then ctx:play_card(cards[1], dull) end
end

return {
    on_enter = function(ctx) revive(ctx, false) end,
    activated = {
        cp_cost = { "any", "any", "any", "any", "any", "any" },
        dull_source = true,
        discard_source = true,
        turn_only = true,
        condition = function(ctx) return ctx:has_card(EARTH) end,
        on_resolve = function(ctx) revive(ctx, true) end,
    },
}

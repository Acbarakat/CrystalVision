-- Edge (20-044L): When Edge enters the field, select 1 of the 3 following
-- actions. If Edge was cast, select up to 3 of the 3 following actions instead.
-- "Choose 1 Forward. It gains +2000 power until the end of the turn." "Choose
-- up to 2 cards from either player's Break Zone. Remove them from the game."
-- "Edge gains Haste until the end of the turn."
-- 《2》《C》: Play Edge onto the field. You can only use this ability during your
-- turn and if Edge is in the Break Zone.
-- BLOCKED (not scripted): selecting more than 1 action when Edge was cast (cast
-- and effect entry are not told apart; 1 is always a legal selection); "《2》
-- 《C》: Play Edge onto the field. ..." (needs abilities usable from the Break
-- Zone, and Crystals)
local FORWARD = { kind = "Forward" }
return {
    on_enter = function(ctx)
        local mode = ctx:select_mode({
            "A Forward gains +2000 power.",
            "Remove up to 2 cards in any Break Zone from the game.",
            "Edge gains Haste.",
        }, { ctx:has_target(FORWARD), true, true })
        if mode == 1 then
            local target = ctx:choose_target(FORWARD)
            if target then target:gain_power(2000) end
        elseif mode == 2 then
            for _, card in ipairs(ctx:select_cards({ scope = "all", count = 2, up_to = true })) do
                ctx:remove_card_from_game(card)
            end
        elseif mode == 3 then
            ctx:source():grant_keyword("Haste")
        end
    end,
}

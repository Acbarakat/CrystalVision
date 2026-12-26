-- Kadaj (11-140S): EX BURST When Kadaj enters the field, select 1 of the 3
-- following actions. Choose 1 Forward. Dull it. Choose up to 2 cards from any
-- player's Break Zone. Remove them from the game. Choose 1 Forward. Until the
-- end of your turn, it gains +2000 power and Brave.
-- At the end of each of your turns, you may remove Kadaj from the game. If you
-- do so, at the end of your opponent's turn, play Kadaj onto the field.
-- BLOCKED (not scripted): "At the end of each of your turns, you may remove
-- Kadaj from the game. ..." (needs an end-of-turn trigger). The third action
-- ends with the current turn, so on an opponent's-turn EX Burst it is shorter
-- than "until the end of your turn".
local FORWARD = { kind = "Forward" }
local ANY_CARD = { scope = "all", count = 2, up_to = true }
local function act(ctx)
    local mode = ctx:select_mode({
        "Dull a Forward.",
        "Remove up to 2 cards in any Break Zone from the game.",
        "A Forward gains +2000 power and Brave.",
    }, { ctx:has_target(FORWARD), true, ctx:has_target(FORWARD) })
    if mode == 1 then
        local target = ctx:choose_target(FORWARD)
        if target then target:dull() end
    elseif mode == 2 then
        for _, card in ipairs(ctx:select_cards(ANY_CARD)) do
            ctx:remove_card_from_game(card)
        end
    elseif mode == 3 then
        local target = ctx:choose_target(FORWARD)
        if not target then return end
        target:gain_power(2000)
        target:grant_keyword("Brave")
    end
end
return { on_enter = act, on_ex_burst = act }

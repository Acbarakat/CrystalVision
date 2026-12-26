-- Nero (18-028C): EX BURST When Nero enters the field, you may search for 1
-- [Card Name (Weiss)] and add it to your hand.
-- When a [Card Name (Weiss)] enters your field, your opponent discards 1 card.
local function find(ctx)
    if ctx:may() then ctx:search_card_name("Weiss") end
end
return {
    on_enter = find,
    on_ex_burst = find,
    character_enter_filter = { name = "Weiss", scope = "mine" },
    on_character_enter = function(ctx) ctx:discard_from_hand("opponent", 1) end,
}

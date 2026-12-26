-- Krile (18-055R): EX BURST When Krile enters the field, select 1 of the 2
-- following actions.
-- "Choose 1 Summon in your Break Zone. Add it to your hand."
-- "Choose 1 [Category (V)] Forward in your Break Zone. Add it to your hand."
local SUMMON = { kind = "Summon" }
local FORWARD = { kind = "Forward", category = "V" }
local function recover(ctx)
    local mode = ctx:select_mode({
        "Add 1 Summon from your Break Zone to your hand.",
        "Add 1 Category V Forward from your Break Zone to your hand.",
    }, { ctx:has_card(SUMMON), ctx:has_card(FORWARD) })
    if mode == 0 then return end
    local cards = ctx:select_cards(mode == 1 and SUMMON or FORWARD)
    if cards[1] then ctx:add_to_hand(cards[1]) end
end
return { on_enter = recover, on_ex_burst = recover }

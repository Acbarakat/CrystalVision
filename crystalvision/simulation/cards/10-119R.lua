-- Verena (10-119R): EX BURST When Verena enters the field, you may search for
-- 1 [Job (Goblin)] or [Card Name (Goblin)] and add it to your hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ any_of = { { job = "Goblin" }, { name = "Goblin" } } })
    if card then ctx:add_to_hand(card) end
end
return { on_enter = find, on_ex_burst = find }

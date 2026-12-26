-- Diana (12-082R): EX BURST When Diana enters the field, you may search for 1
-- Forward of cost 1 and add it to your hand.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ kind = "Forward", cost = { 1 } })
    if card then ctx:add_to_hand(card) end
end
return { on_enter = find, on_ex_burst = find }

-- Thordan VII (6-108R): EX BURST When Thordan VII enters the field, you may
-- search for 1 card and add it to your hand.
-- When Thordan VII is put from the field into the Break Zone, draw 1 card.
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({}, true)
    if card then ctx:add_to_hand(card) end
end
return {
    on_enter = find,
    on_ex_burst = find,
    on_leave_field = function(ctx)
        if ctx:leave_zone() == "break_zone" then ctx:draw(1) end
    end,
}

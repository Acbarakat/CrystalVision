-- Bahamut Fury: discard a card for 7000 damage, otherwise deal 5000.
local function fury(ctx)
    local target = ctx:choose_forward()
    if target then
        local amount = 5000
        if ctx:discard_card() then amount = 7000 end
        target:deal_damage(amount)
    end
end

return {
    on_play = fury,
    on_ex_burst = fury,
}

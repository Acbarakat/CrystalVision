-- Lenne: When Lenne forms a party with [Card Name (Yuna)] and attacks, you may
-- search for 1 Summon and cast it without paying the cost. If you do not
-- cast it, put the Summon into the Break Zone. If you cast a Summon of cost 5
-- or more with this ability, put Lenne into the Break Zone.
local function party_with_yuna(ctx)
    if not ctx:is_party_attack() then return false end
    for _, member in ipairs(ctx:party_members()) do
        if member:has_name("Yuna") then return true end
    end
    return false
end

return {
    on_attack = function(ctx)
        if not party_with_yuna(ctx) or not ctx:may() then return end
        local cost = ctx:search_summon_cast()
        if cost and cost >= 5 then
            local lenne = ctx:source()
            if lenne and lenne:is_on_field() then lenne:put_in_break_zone() end
        end
    end,
}
